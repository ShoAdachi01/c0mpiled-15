from __future__ import annotations

import json
import random
from dataclasses import asdict
from io import BytesIO
from urllib.error import HTTPError, URLError

import pytest
from toy_tasks import ArithmeticTask

from evolft.advisor import OpenAICompatAdvisor, build_advisor
from evolft.buffer import TrainingBuffer
from evolft.types import Problem, RolloutRecord, RunConfig, VerifyResult
from power_pcb.benchmarks import resolve_spec
from power_pcb.task import PowerPcbTask


def test_frontier_http_and_raw_verifier_feedback(monkeypatch) -> None:
    responses = iter(["OK", "draft one", "draft two", "final answer"])
    requests = []

    def open_request(request, *, timeout):
        requests.append(json.loads(request.data))
        assert request.full_url == "https://example.test/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer test-key"
        assert timeout == 10
        return BytesIO(
            json.dumps(
                {
                    "choices": [{"message": {"content": next(responses)}}],
                }
            ).encode()
        )

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("evolft.advisor.urlopen", open_request)
    task = ArithmeticTask()
    problem = task.get_seeds()[0]
    first = VerifyResult(False, 0.4, "checksum mismatch", {"required": [7, 2]})
    second = VerifyResult(False, 0.8, "rounding mismatch", {"delta": -1})
    final = VerifyResult(True, 1.0, "ok")
    verified = {
        "draft one": first,
        "draft two": second,
        "final answer": final,
    }

    advisor = OpenAICompatAdvisor("https://example.test/v1/", "frontier", timeout=10)
    advisor.preflight_check()
    assert requests.pop() == {
        "model": "frontier",
        "messages": [{"role": "user", "content": "Reply OK"}],
    }
    assert advisor.solve(task, problem, verified.__getitem__) == ("final answer", final)
    assert requests[0]["model"] == "frontier"
    assert requests[0]["messages"][-1]["content"] == problem.prompt
    for index, (previous, result) in enumerate([("draft one", first), ("draft two", second)], 1):
        messages = requests[index]["messages"]
        assert messages[-2] == {"role": "assistant", "content": previous}
        assert json.loads(messages[-1]["content"].split("\n", 1)[1]) == asdict(result)


@pytest.mark.parametrize(
    ("status", "reason", "match"),
    [
        (400, "Bad Request", "HTTP 400"),
        (401, "Unauthorized", "HTTP 401"),
        (403, "Forbidden", "HTTP 403"),
        (404, "Not Found", "HTTP 404"),
        (None, "DNS resolution failed", "DNS resolution failed"),
    ],
)
def test_frontier_request_errors_raise(monkeypatch, status, reason, match) -> None:
    def unavailable(request, *, timeout):
        if status is None:
            raise URLError(reason)
        raise HTTPError(request.full_url, status, reason, hdrs=None, fp=None)

    monkeypatch.setattr("evolft.advisor.urlopen", unavailable)
    advisor = OpenAICompatAdvisor("https://example.test/v1", "frontier")
    task = ArithmeticTask()
    seeds = task.get_seeds()

    def verify(_):
        pytest.fail("An API failure must not reach the verifier")

    with pytest.raises(RuntimeError, match=match):
        advisor.preflight_check()
    with pytest.raises(RuntimeError, match=match):
        advisor.solve(task, seeds[0], verify)
    with pytest.raises(RuntimeError, match=match):
        advisor.propose_problems(task, seeds, {}, [], 2, random.Random(5))
    result = VerifyResult(False, 0.1, "wrong")
    assert advisor.judge(task, seeds[0], "", result) == (False, 0.1, "wrong")


def test_openrouter_distillation_routing_survives_config_round_trip(monkeypatch) -> None:
    config = RunConfig(
        frontier_base_url="https://openrouter.ai/api/v1",
        frontier_model="deepseek/deepseek-v4.1-flash-1017",
        openrouter_distillation_provider="deepseek",
    )

    def open_request(request, *, timeout):
        assert json.loads(request.data)["provider"] == {
            "only": ["deepseek"],
            "allow_fallbacks": False,
            "enforce_distillable_text": True,
        }
        return BytesIO(b'{"choices":[{"message":{"content":"OK"}}]}')

    monkeypatch.setattr("evolft.advisor.urlopen", open_request)
    advisor = build_advisor(RunConfig.from_dict(config.to_dict()))
    advisor.preflight_check()


def test_retry_cap_and_proposal_fallback(monkeypatch) -> None:
    task = ArithmeticTask()
    seeds = task.get_seeds()
    advisor = OpenAICompatAdvisor("https://example.test/v1", "frontier")
    attempts = []

    def malformed(messages):
        attempts.append(messages.copy())
        return "invalid JSON"

    monkeypatch.setattr(advisor, "_chat", malformed)
    failure = VerifyResult(False, 0.1, "wrong")
    assert advisor.solve(task, seeds[0], lambda _: failure, max_retries=1) == (
        "invalid JSON",
        failure,
    )
    assert len(attempts) == 2
    fallbacks = advisor.propose_problems(task, seeds, {}, [], 2, random.Random(5))
    assert len(fallbacks) == 2
    assert all(problem.is_replay and problem is not seeds[0] for problem in fallbacks)


def test_malformed_frontier_response_falls_back(monkeypatch) -> None:
    def malformed_envelope(request, *, timeout):
        return BytesIO(b"{}")

    monkeypatch.setattr("evolft.advisor.urlopen", malformed_envelope)
    task = ArithmeticTask()
    seeds = task.get_seeds()
    advisor = OpenAICompatAdvisor("https://example.test/v1", "frontier")
    failure = VerifyResult(False, 0.1, "wrong")
    with pytest.raises(RuntimeError, match="Frontier preflight.*response format"):
        advisor.preflight_check()
    assert advisor.solve(task, seeds[0], lambda _: failure)[1].reason == "frontier_api_error"
    assert len(advisor.propose_problems(task, seeds, {}, [], 2, random.Random(5))) == 2
    assert advisor.judge(task, seeds[0], "", failure) == (False, 0.1, "wrong")


def test_frontier_proposals_preserve_power_pcb_metadata(monkeypatch) -> None:
    task = PowerPcbTask()
    seeds = task.get_seeds()
    seed = seeds[0]
    advisor = OpenAICompatAdvisor("https://example.test/v1", "frontier")
    failures = {"reason_counts": {"drc_component_overlap": 3}}
    scores = [{"problem_id": seed.id, "local_best_score": 0.56}]
    prompt = seed.prompt + "\nReview the component spacing before submitting."

    def propose(messages):
        request = json.loads(messages[-1]["content"])
        assert request["failures"] == failures
        assert request["recent_scores"] == scores
        assert request["seeds"][0] == {"id": seed.id, "prompt": seed.prompt}
        return (
            "```json\n"
            + json.dumps(
                [
                    {"source_seed_id": seed.id, "prompt": prompt, "metadata": {"ignored": True}},
                    {"source_seed_id": "unknown", "prompt": "invalid"},
                ]
            )
            + "\n```"
        )

    monkeypatch.setattr(advisor, "_chat", propose)
    proposed, replay = advisor.propose_problems(task, seeds, failures, scores, 2, random.Random(5))
    assert proposed.source_seed_id == seed.id
    assert proposed.metadata == seed.metadata
    assert proposed.metadata["power_spec"] is not seed.metadata["power_spec"]
    assert resolve_spec(proposed.prompt, proposed.metadata) == resolve_spec(seed.prompt, seed.metadata)
    assert replay.is_replay


def rollout(problem: Problem, passed: bool, score: float, completion: str = "answer") -> RolloutRecord:
    return RolloutRecord(
        problem.id,
        None,
        score,
        passed,
        reason="ok" if passed else "wrong",
        prompt=problem.prompt,
        completion=completion,
    )


def test_buffer_admits_all_fail_grpo_only_with_enough_score_spread() -> None:
    buffer = TrainingBuffer()
    for problem_id, scores in [
        ("varied", [0.0, 0.14, 0.32, 0.58]),
        ("tied", [0.14, 0.14]),
        ("below_threshold", [0.1, 0.14]),
        ("at_threshold", [0.1, 0.15]),
        ("single", [0.58]),
    ]:
        problem = Problem(problem_id, problem_id)
        local = [rollout(problem, False, score) for score in scores]
        buffer.add_outcome(problem, local, rollout(problem, False, 0.0))

    assert {problem.id: [row.score for row in rows] for problem, rows in buffer.grpo_pool.values()} == {
        "varied": [0.0, 0.14, 0.32, 0.58],
        "at_threshold": [0.1, 0.15],
    }


def test_buffer_keeps_highest_verified_sft_example_per_problem() -> None:
    buffer = TrainingBuffer()
    problem = Problem("pcb", "Design a PCB")
    lower = rollout(problem, True, 0.8, '{"design": "two  layers"}')
    higher = rollout(problem, True, 0.9, ' {\n  "design":  "two  layers"\n} ')
    for frontier in [lower, higher, lower, rollout(problem, False, 1.0, "{}")]:
        buffer.add_outcome(problem, [], frontier)

    assert not buffer.should_trigger_ft(2, 2)
    (best,) = buffer.sft_pool.values()
    assert best.score == 0.9
    assert best.completion == lower.completion

    restored = TrainingBuffer.from_dict(
        {
            "sft_pool": {"old-lower": lower.to_dict(), "old-higher": higher.to_dict()},
        }
    )
    assert restored.sft_pool == {"old-higher": best}
    assert not restored.should_trigger_ft(2, 2)
    restored.consume_for_ft(1, [], ["old-higher"])
    assert not restored.sft_pool


def test_buffer_routes_and_deduplicates_verified_examples() -> None:
    buffer = TrainingBuffer()
    hard = Problem("hard", "hard prompt")
    mixed = Problem("mixed", "mixed prompt")
    easy = Problem("easy", "easy prompt")
    dropped = Problem("dropped", "dropped prompt")
    unsolved = Problem("unsolved", "unsolved prompt")

    for _ in range(2):
        buffer.add_outcome(hard, [rollout(hard, False, 0.95)], rollout(hard, True, 0.5))
    assert len(buffer.sft_pool) == 1

    mixed_rows = [rollout(mixed, True, 0.8), rollout(mixed, False, 0.4)]
    buffer.add_outcome(mixed, mixed_rows, rollout(mixed, True, 0.95))
    buffer.add_outcome(easy, [rollout(easy, True, 0.9)], rollout(easy, True, 1.0))
    buffer.add_outcome(
        dropped,
        [rollout(dropped, True, 0.8), rollout(dropped, False, 0.5)],
        rollout(dropped, False, 0.0),
        dropped=True,
    )
    buffer.add_outcome(unsolved, [rollout(unsolved, False, 0.3)], rollout(unsolved, False, 0.4))

    assert len(buffer.grpo_pool) == 1
    assert len(buffer.sft_pool) == 2
    assert buffer.failure_log["reason_counts"] == {"wrong": 7}
    assert [entry["problem_id"] for entry in buffer.failure_log["unsolved_problems"]] == ["unsolved"]
    assert not buffer.should_trigger_ft(2, 3)
    assert buffer.should_trigger_ft(1, 3) and buffer.should_trigger_ft(2, 2)
    assert not buffer.should_trigger_ft(2, None)

    restored = TrainingBuffer.from_dict(json.loads(json.dumps(buffer.to_dict())))
    assert restored == buffer
    grpo_keys, sft_keys = restored.select_for_ft(1, 1)
    restored.consume_for_ft(1, grpo_keys, sft_keys)
    restored.consume_for_ft(1, grpo_keys, list(restored.sft_pool))
    assert not restored.grpo_pool
    assert next(iter(restored.sft_pool.values())).problem_id == mixed.id
