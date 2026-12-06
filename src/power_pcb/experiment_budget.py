"""Usage accounting for the budget-matched PowerPCB experiment."""

from __future__ import annotations

import json
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from threading import Lock
from typing import Any

from evolft.advisor import OpenAICompatAdvisor, _FrontierRequestError
from evolft.types import Problem, TaskSpec, VerifyResult

# The routing ceiling also applies to retries and few-shot prompt tokens.
PROMPT_PER_MILLION = Decimal("0.194")
COMPLETION_PER_MILLION = Decimal("0.70")
MAX_COMPLETION_TOKENS = 6144


class BudgetedTeacher(OpenAICompatAdvisor):
    def __init__(self, *args: Any, limit: Decimal, ledger: Path, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.limit = limit
        self.ledger = ledger
        self.spent = Decimal(0)
        self.reserved = Decimal(0)
        self.calls = 0
        self.examples: list[tuple[str, str]] = []
        self.lock = Lock()

    def _write(self, row: dict) -> None:
        with self.ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"at_unix": time.time(), **row}) + "\n")

    def _post(self, body: dict[str, Any]) -> Any:
        # One UTF-8 byte per input token, plus room for message framing.
        messages = body["messages"]
        input_bound = sum(len(msg["content"].encode()) + 32 for msg in messages) + 256
        ceiling = (input_bound * PROMPT_PER_MILLION + MAX_COMPLETION_TOKENS * COMPLETION_PER_MILLION) / 1_000_000
        with self.lock:
            if self.calls >= 27 or self.spent + self.reserved + ceiling > self.limit:
                raise _FrontierRequestError("Teacher API budget exhausted before request")
            self.calls += 1
            call = self.calls
            self.reserved += ceiling
            self._write({"call": call, "reserved_usd": str(ceiling)})
        body = {
            **body,
            "max_tokens": MAX_COMPLETION_TOKENS,
            "temperature": 0,
            "reasoning": {"effort": "low"},
            "provider": {
                **body["provider"],
                "max_price": {"prompt": float(PROMPT_PER_MILLION), "completion": float(COMPLETION_PER_MILLION)},
                "require_parameters": True,
            },
        }
        try:
            payload = super()._post(body)
            usage = payload.get("usage") or {}
            raw_cost = usage.get("cost")
            if raw_cost is None:
                raise _FrontierRequestError("OpenRouter response missing actual usage cost")
            cost = Decimal(str(raw_cost))
            if not cost.is_finite() or cost < 0:
                raise _FrontierRequestError("OpenRouter returned an invalid usage cost")
        except (_FrontierRequestError, AttributeError, InvalidOperation, ValueError) as exc:
            # A disconnect may still have incurred a charge. Keep the reservation
            # until the provider's ledger can reconcile it.
            with self.lock:
                self._write({"call": call, "status": "unreconciled", "error": type(exc).__name__})
            raise _FrontierRequestError("Teacher request is unreconciled") from exc
        with self.lock:
            self.spent += cost
            self.reserved -= ceiling
            self._write(
                {
                    "call": call,
                    "id": payload.get("id"),
                    "cost_usd": str(cost),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                }
            )
            if cost > ceiling:
                self.calls = 27
                raise _FrontierRequestError("OpenRouter charge exceeded the reserved estimate")
        return payload

    def answer(
        self,
        task: TaskSpec,
        problem: Problem,
        examples: list[tuple[str, str]],
        verify,
        retries: int,
    ) -> tuple[str, VerifyResult]:
        messages = [{"role": "system", "content": task.system_prompt}]
        for prompt, completion in examples:
            messages.extend(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": completion},
                ]
            )
        messages.append({"role": "user", "content": problem.prompt})
        completion = ""
        result = VerifyResult(False, 0.0, "frontier_api_error")
        for attempt in range(retries + 1):
            try:
                completion, _ = self._complete(messages)
            except _FrontierRequestError as exc:
                if not completion:
                    result = VerifyResult(False, 0.0, str(exc))
                return completion, result
            except ValueError as exc:
                if str(exc) == "No completion text":
                    result = VerifyResult(False, 0.0, "empty_teacher_completion")
                return completion, result
            except (KeyError, IndexError, TypeError):
                return completion, result
            result = verify(completion)
            if result.passed or attempt == retries:
                break
            feedback = {
                "reason": result.reason,
                **result.details.get("retry_feedback", {}),
            }
            messages.extend(
                [
                    {"role": "assistant", "content": completion},
                    {
                        "role": "user",
                        "content": "Revise your design using this verifier result. "
                        "Shifts are signed mm. Null means the footprint cannot fit on that axis. "
                        + json.dumps(feedback),
                    },
                ]
            )
        return completion, result

    def solve(self, task, problem, verify_fn, max_retries=2):
        return self.answer(task, problem, self.examples, verify_fn, min(max_retries, 1))
