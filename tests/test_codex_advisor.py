from __future__ import annotations

import json
import random
import subprocess
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import pytest
from toy_tasks import ArithmeticTask

from evolft.advisor import CodexAgentAdvisor, OpenAICompatAdvisor, build_advisor
from evolft.types import RunConfig, VerifyResult


@pytest.mark.parametrize("repair_passes", [True, False])
def test_codex_exec_reads_output_and_retries_with_verifier_feedback(monkeypatch, repair_passes):
    task = ArithmeticTask()
    problem = task.get_seeds()[0]
    failure = VerifyResult(False, 0.4, "checksum mismatch", {"expected": ["値", 7]})
    repair = VerifyResult(repair_passes, 0.8, "second result")
    drafts = iter(["draft", " revised answer\n"])
    calls = []

    def run(command, *, input, text, capture_output):
        assert command[:5] == ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "-o"]
        assert command[6:] == ["-m", "frontier", "-c", 'model_reasoning_effort="medium"', "-"]
        assert text and capture_output
        output_path = Path(command[5])
        output_path.write_text(next(drafts), encoding="utf-8")
        calls.append((input, output_path))
        return subprocess.CompletedProcess(command, 0, stdout="different stdout", stderr="")

    monkeypatch.setattr("evolft.advisor.subprocess.run", run)
    advisor = CodexAgentAdvisor(model="frontier", reasoning_effort="medium")
    results = {"draft": failure, " revised answer\n": repair}
    retries = 2 if repair_passes else 1
    assert advisor.solve(task, problem, results.__getitem__, max_retries=retries) == (
        " revised answer\n",
        repair,
    )
    (initial, first_output), (retry, second_output) = calls
    assert task.system_prompt in initial
    assert problem.prompt in initial
    assert retry.startswith(initial)
    assert "draft" in retry
    assert json.loads(retry.rsplit("\n", 1)[-1]) == asdict(failure)
    assert not first_output.exists()
    assert not second_output.exists()


def test_codex_exec_failure_raises(monkeypatch):
    def run(command, **kwargs):
        assert command[6:] == ["-"]
        return subprocess.CompletedProcess(command, 2, stdout="", stderr="invalid model")

    monkeypatch.setattr("evolft.advisor.subprocess.run", run)
    task = ArithmeticTask()
    with pytest.raises(RuntimeError, match="codex exec exited with code 2: invalid model"):
        CodexAgentAdvisor().solve(task, task.get_seeds()[0], lambda _: pytest.fail("unexpected verification"))


def test_codex_preflight_checks_path(monkeypatch):
    advisor = CodexAgentAdvisor()
    monkeypatch.setattr("evolft.advisor.shutil.which", {"codex": "/bin/codex"}.get)
    advisor.preflight_check()
    monkeypatch.setattr("evolft.advisor.shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="codex.*PATH"):
        advisor.preflight_check()


@pytest.mark.parametrize(
    ("url", "effort"),
    [
        ("codex", None),
        ("codex://", None),
        ("codex://medium", "medium"),
    ],
)
def test_build_advisor_routes_codex(url, effort):
    advisor = build_advisor(RunConfig(frontier_base_url=url, frontier_model="frontier"))
    assert isinstance(advisor, CodexAgentAdvisor)
    assert advisor.model == "frontier"
    assert advisor.reasoning_effort == effort


def test_codex_proposes_and_judges(monkeypatch):
    task = ArithmeticTask()
    seed = task.get_seeds()[0]
    prompt = seed.prompt + "\nDouble-check the result."
    verification = VerifyResult(True, 1.0, "ok")
    outputs = iter(
        [
            json.dumps([{"source_seed_id": seed.id, "prompt": prompt}]),
            json.dumps({"passed": True, "score": 0.9, "reason": "valid"}),
        ]
    )
    prompts = []

    def run(command, *, input, **kwargs):
        prompts.append(input)
        Path(command[5]).write_text(next(outputs), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("evolft.advisor.subprocess.run", run)
    advisor = CodexAgentAdvisor()
    (proposal,) = advisor.propose_problems(task, [seed], {}, [], 1, random.Random(0))
    assert (proposal.source_seed_id, proposal.prompt, proposal.metadata) == (seed.id, prompt, seed.metadata)
    assert json.loads(prompts[0].rsplit("\n", 1)[-1])["seeds"] == [{"id": seed.id, "prompt": seed.prompt}]
    assert advisor.judge(task, proposal, "candidate", verification) == (True, 0.9, "valid")
    assert json.loads(prompts[1].rsplit("\n", 1)[-1])["verification"] == asdict(verification)


def test_openai_responses_chains_repairs_and_extracts_text(monkeypatch):
    task = ArithmeticTask()
    problem = task.get_seeds()[0]
    failure_one = VerifyResult(False, 0.4, "checksum mismatch", {"expected": [7, 2]})
    failure_two = VerifyResult(False, 0.7, "rounding mismatch", {"delta": -1})
    passed = VerifyResult(True, 1.0, "ok")
    results = {"first draft": failure_one, "second draft": failure_two, "final answer": passed}
    payloads = iter(
        [
            {"id": "resp_preflight", "output_text": "OK"},
            {
                "id": "resp_first",
                "output": [
                    {"type": "reasoning", "summary": []},
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "first "},
                            {"type": "output_text", "text": "draft"},
                        ],
                    },
                ],
            },
            {"id": "resp_second", "output_text": "second draft"},
            {"id": "resp_final", "output_text": "final answer"},
        ]
    )
    requests = []

    def open_request(request, *, timeout):
        assert request.full_url == "https://api.openai.com/v1/responses"
        assert request.get_method() == "POST"
        assert request.get_header("Authorization") == "Bearer test-key"
        requests.append(json.loads(request.data))
        return BytesIO(json.dumps(next(payloads)).encode())

    monkeypatch.setattr("evolft.advisor.urlopen", open_request)
    advisor = OpenAICompatAdvisor("https://api.openai.com/v1/", "frontier", api_key="test-key")
    advisor.preflight_check()
    assert advisor.solve(task, problem, results.__getitem__) == ("final answer", passed)
    preflight, start, retry_one, retry_two = requests
    assert preflight == {"model": "frontier", "input": [{"role": "user", "content": "Reply OK"}]}
    assert start == {
        "model": "frontier",
        "input": [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": problem.prompt},
        ],
    }
    for retry, previous_id, failure in [
        (retry_one, "resp_first", failure_one),
        (retry_two, "resp_second", failure_two),
    ]:
        assert retry.keys() == {"model", "input", "previous_response_id"}
        assert retry["model"] == "frontier"
        assert retry["previous_response_id"] == previous_id
        (feedback,) = retry["input"]
        assert feedback["role"] == "user"
        assert json.loads(feedback["content"].split("\n", 1)[1]) == asdict(failure)


@pytest.mark.parametrize(
    ("base_url", "mode", "endpoint", "payload"),
    [
        (
            "https://api.openai.com/v1",
            "chat",
            "chat/completions",
            {
                "choices": [{"message": {"content": "OK"}}],
            },
        ),
        ("https://example.test/v1", "responses", "responses", {"output_text": "OK"}),
    ],
)
def test_openai_api_mode_overrides_auto(monkeypatch, base_url, mode, endpoint, payload):
    def open_request(request, *, timeout):
        assert request.full_url == f"{base_url}/{endpoint}"
        return BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr("evolft.advisor.urlopen", open_request)
    OpenAICompatAdvisor(base_url, "frontier", api_mode=mode).preflight_check()
