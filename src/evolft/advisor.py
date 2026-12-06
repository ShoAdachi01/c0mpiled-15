"""Frontier problem proposals, solving with verifier feedback, and optional judging."""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, replace
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, Protocol
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from evolft.trainer import MockTrainer
from evolft.types import Problem, RunConfig, TaskSpec, VerifyResult

Verify = Callable[[str], VerifyResult]
_RESPONSE_ERRORS = (ValueError, KeyError, IndexError, TypeError)


class _FrontierRequestError(RuntimeError):
    pass


class Advisor(Protocol):
    def preflight_check(self) -> None: ...

    def propose_problems(
        self,
        task: TaskSpec,
        seeds: list[Problem],
        failure_summary: dict[str, Any],
        solved_summary: list[dict[str, Any]],
        count: int,
        rng: random.Random,
    ) -> list[Problem]: ...

    def solve(
        self,
        task: TaskSpec,
        problem: Problem,
        verify_fn: Verify,
        max_retries: int = 2,
    ) -> tuple[str, VerifyResult]: ...

    def judge(
        self,
        task: TaskSpec,
        problem: Problem,
        completion: str,
        verify_result: VerifyResult,
    ) -> tuple[bool, float, str]: ...


def replay_seeds(seeds: list[Problem], count: int, rng: random.Random) -> list[Problem]:
    return [
        replace(seed, metadata=deepcopy(seed.metadata), is_replay=True, source_kind="replay")
        for seed in rng.sample(seeds, min(count, len(seeds)))
    ]


def _json_response(text: str) -> Any:
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3]
    return json.loads(text)


class _PromptAdvisor:
    def _complete(
        self,
        messages: list[dict[str, str]],
        previous_response_id: str | None = None,
    ) -> tuple[str, str | None]:
        raise NotImplementedError

    def propose_problems(
        self,
        task: TaskSpec,
        seeds: list[Problem],
        failure_summary: dict[str, Any],
        solved_summary: list[dict[str, Any]],
        count: int,
        rng: random.Random,
    ) -> list[Problem]:
        if count <= 0 or not seeds:
            return []
        by_id = {seed.id: seed for seed in seeds}
        examples = [{"id": seed.id, "prompt": seed.prompt} for seed in seeds]
        context = {
            "task": task.description,
            "count": count,
            "seeds": examples,
            "failures": failure_summary,
            "recent_scores": solved_summary,
        }
        try:
            completion, _ = self._complete(
                [
                    {
                        "role": "system",
                        "content": (
                            "Propose new solvable problems or lemmas for the given task. "
                            "Each proposal must keep the chosen seed's verifier contract, "
                            "instance inputs, and answer requirements because its verifier "
                            "metadata will be copied unchanged. Use the failures and scores "
                            "to choose productive variants. Return a JSON array of objects "
                            "with source_seed_id and prompt."
                        ),
                    },
                    {"role": "user", "content": json.dumps(context, ensure_ascii=False, default=str)},
                ]
            )
            rows = _json_response(completion)
            if not isinstance(rows, list):
                raise ValueError("Expected a JSON array")
        except _RESPONSE_ERRORS:
            return replay_seeds(seeds, count, rng)

        problems = []
        seen = {seed.prompt.strip() for seed in seeds}
        for row in rows:
            if not isinstance(row, dict):
                continue
            seed_id = row.get("source_seed_id")
            prompt = row.get("prompt")
            if not isinstance(seed_id, str) or seed_id not in by_id or not isinstance(prompt, str):
                continue
            prompt = prompt.strip()
            if not prompt or prompt in seen:
                continue
            seen.add(prompt)
            seed = by_id[seed_id]
            digest = hashlib.sha256(f"{seed.id}\0{prompt}".encode()).hexdigest()[:20]
            problems.append(
                Problem(
                    id=f"frontier_{digest}",
                    prompt=prompt,
                    metadata=deepcopy(seed.metadata),
                    source_seed_id=seed.id,
                    source_kind="frontier",
                )
            )
            if len(problems) == count:
                break
        return problems + replay_seeds(seeds, count - len(problems), rng)

    def solve(
        self,
        task: TaskSpec,
        problem: Problem,
        verify_fn: Verify,
        max_retries: int = 2,
    ) -> tuple[str, VerifyResult]:
        messages = [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": problem.prompt},
        ]
        completion = ""
        result = VerifyResult(False, 0.0, "frontier_api_error")
        previous_response_id = None
        for attempt in range(max_retries + 1):
            try:
                candidate, previous_response_id = self._complete(messages, previous_response_id)
            except _RESPONSE_ERRORS:
                return completion, result
            completion = candidate
            result = verify_fn(completion)
            if result.passed or attempt == max_retries:
                break
            messages.extend(
                [
                    {"role": "assistant", "content": completion},
                    {
                        "role": "user",
                        "content": (
                            "The verifier returned this result. Revise your solution.\n"
                            + json.dumps(asdict(result), ensure_ascii=False, default=str)
                        ),
                    },
                ]
            )
        return completion, result

    def judge(
        self,
        task: TaskSpec,
        problem: Problem,
        completion: str,
        verify_result: VerifyResult,
    ) -> tuple[bool, float, str]:
        try:
            judgment, _ = self._complete(
                [
                    {
                        "role": "system",
                        "content": (
                            "Check whether the candidate satisfies the task as stated. "
                            "Return a JSON object with passed (boolean), score (0 to 1), and reason."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "task": task.description,
                                "problem": problem.prompt,
                                "completion": completion,
                                "verification": asdict(verify_result),
                            },
                            ensure_ascii=False,
                            default=str,
                        ),
                    },
                ]
            )
            verdict = _json_response(judgment)
            passed, score, reason = verdict["passed"], verdict["score"], verdict["reason"]
            if not isinstance(passed, bool) or not isinstance(reason, str):
                raise ValueError("Invalid judge verdict")
            if type(score) not in (float, int) or not 0 <= score <= 1:
                raise ValueError("Invalid judge score")
            return passed, float(score), reason
        except (_FrontierRequestError, *_RESPONSE_ERRORS):
            return verify_result.passed, verify_result.score, verify_result.reason


class OpenAICompatAdvisor(_PromptAdvisor):
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        timeout: float = 90.0,
        api_mode: Literal["auto", "responses", "chat"] = "auto",
        openrouter_distillation_provider: str | None = None,
    ) -> None:
        base_url = base_url.rstrip("/")
        self._uses_responses = api_mode == "responses" or (api_mode == "auto" and "api.openai.com" in base_url)
        self.url = base_url + ("/responses" if self._uses_responses else "/chat/completions")
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.timeout = timeout
        self.openrouter_distillation_provider = openrouter_distillation_provider

    def _post(self, body: dict[str, Any]) -> Any:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            request = Request(self.url, data=json.dumps(body).encode(), headers=headers, method="POST")
            with urlopen(request, timeout=self.timeout) as response:
                raw_payload = response.read()
        except HTTPError as exc:
            raise _FrontierRequestError(
                f"Frontier request for model {self.model!r} failed with HTTP {exc.code} "
                f"({exc.reason}). Check the API key, model, and base URL."
            ) from exc
        except (OSError, HTTPException, ValueError) as exc:
            raise _FrontierRequestError(
                f"Frontier request for model {self.model!r} failed: {exc}. Check the base URL and connectivity."
            ) from exc
        return json.loads(raw_payload)

    def _chat(self, messages: list[dict[str, str]]) -> str:
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.openrouter_distillation_provider:
            body["provider"] = {
                "only": [self.openrouter_distillation_provider],
                "allow_fallbacks": False,
                "enforce_distillable_text": True,
            }
        payload = self._post(body)
        completion = payload["choices"][0]["message"]["content"]
        if not isinstance(completion, str) or not completion.strip():
            raise ValueError("No completion text")
        return completion

    def _complete(
        self,
        messages: list[dict[str, str]],
        previous_response_id: str | None = None,
    ) -> tuple[str, str | None]:
        if not self._uses_responses:
            return self._chat(messages), None

        body: dict[str, Any] = {"model": self.model, "input": messages}
        if previous_response_id:
            body["previous_response_id"] = previous_response_id
            body["input"] = messages[-1:]

        payload = self._post(body)
        if not isinstance(payload, dict):
            raise ValueError("Expected a response object")
        completion = payload.get("output_text")
        if not isinstance(completion, str) or not completion.strip():
            completion = "".join(
                part["text"]
                for item in payload.get("output", [])
                if isinstance(item, dict)
                for part in item.get("content", [])
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
        if not completion.strip():
            raise ValueError("No completion text")
        response_id = payload.get("id")
        return completion, response_id if isinstance(response_id, str) else None

    def preflight_check(self) -> None:
        try:
            self._complete([{"role": "user", "content": "Reply OK"}])
        except _RESPONSE_ERRORS as exc:
            raise RuntimeError(
                f"Frontier preflight for model {self.model!r} failed: {exc}. Check the base URL and response format."
            ) from exc


class CodexAgentAdvisor(_PromptAdvisor):
    """Use the Codex CLI for frontier proposals, solutions, and judgments."""

    def __init__(self, model: str | None = None, reasoning_effort: str | None = None) -> None:
        self.model = model
        self.reasoning_effort = reasoning_effort

    def preflight_check(self) -> None:
        if shutil.which("codex") is None:
            raise RuntimeError("Codex CLI executable 'codex' was not found on PATH")

    def _complete(
        self,
        messages: list[dict[str, str]],
        previous_response_id: str | None = None,
    ) -> tuple[str, str | None]:
        prompt = "\n\n".join(f"{message['role'].capitalize()}:\n{message['content']}" for message in messages)
        with TemporaryDirectory(prefix="evolft-codex-") as directory:
            output_path = Path(directory) / "last-message.txt"
            command = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "-o", str(output_path)]
            if self.model:
                command.extend(["-m", self.model])
            if self.reasoning_effort:
                command.extend(["-c", f"model_reasoning_effort={json.dumps(self.reasoning_effort)}"])
            command.append("-")
            try:
                process = subprocess.run(command, input=prompt, text=True, capture_output=True)
            except OSError as exc:
                raise RuntimeError(f"Could not run codex exec: {exc}") from exc
            if process.returncode:
                raise RuntimeError(f"codex exec exited with code {process.returncode}: {process.stderr.strip()}")
            try:
                completion = output_path.read_text(encoding="utf-8")
            except OSError as exc:
                raise RuntimeError(f"Could not read the final codex exec message: {exc}") from exc
        if not completion.strip():
            raise ValueError("No completion text")
        return completion, None


class MockAdvisor:
    """Offline advisor that replays seeds and synthesizes built-in CPU mock answers."""

    def preflight_check(self) -> None:
        pass

    def propose_problems(
        self,
        task: TaskSpec,
        seeds: list[Problem],
        failure_summary: dict[str, Any],
        solved_summary: list[dict[str, Any]],
        count: int,
        rng: random.Random,
    ) -> list[Problem]:
        return replay_seeds(seeds, count, rng)

    def solve(
        self,
        task: TaskSpec,
        problem: Problem,
        verify_fn: Verify,
        max_retries: int = 2,
    ) -> tuple[str, VerifyResult]:
        mock = MockTrainer(RunConfig(trainer="mock"))
        mock.bind_task(task)
        completion = mock._synthesize_completion(problem.prompt, correct=True)
        return completion, verify_fn(completion)

    def judge(
        self,
        task: TaskSpec,
        problem: Problem,
        completion: str,
        verify_result: VerifyResult,
    ) -> tuple[bool, float, str]:
        return verify_result.passed, verify_result.score, verify_result.reason


def build_advisor(config: RunConfig) -> Advisor:
    base_url = config.frontier_base_url
    if base_url and (base_url == "codex" or base_url.startswith("codex://")):
        _, _, effort = base_url.partition("://")
        return CodexAgentAdvisor(model=config.frontier_model, reasoning_effort=effort or None)
    if not base_url and not config.frontier_model:
        return MockAdvisor()
    if not base_url or not config.frontier_model:
        raise ValueError("--frontier-base-url and --frontier-model must be set together")
    return OpenAICompatAdvisor(
        base_url,
        config.frontier_model,
        config.frontier_api_key,
        openrouter_distillation_provider=config.openrouter_distillation_provider,
    )
