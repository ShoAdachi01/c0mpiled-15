"""Tests for built-in verifiable TaskSpecs (`json_extract` and `python_code`)."""

from __future__ import annotations

import json
import random

from evolft.registry import list_builtin_tasks, load_task_spec
from evolft.tasks.json_extract import JsonExtractTask
from evolft.tasks.python_code import PythonCodeTask


def test_registry_lists_and_loads_builtins() -> None:
    names = [n for n, _ in list_builtin_tasks()]
    assert "json_extract" in names
    assert "python_code" in names
    assert isinstance(load_task_spec("json_extract"), JsonExtractTask)
    assert isinstance(load_task_spec("python_code"), PythonCodeTask)


def test_json_extract_perfect_partial_and_malformed_scoring() -> None:
    task = JsonExtractTask()
    seeds = task.get_seeds()
    holdout = task.get_holdout()
    assert len(seeds) >= 12
    assert len(holdout) >= 12

    prob = seeds[0]
    exp = prob.metadata["expected"]

    # Perfect strict output -> 1.0 & passed
    perfect = (
        f"<reasoning>Checked active lines and tax.</reasoning>\n"
        f"<json>{json.dumps(exp)}</json>"
    )
    res_ok = task.verify(prob.prompt, perfect, prob.metadata)
    assert res_ok.passed is True
    assert res_ok.score == 1.0

    # Qwen3 <think> prefix before <reasoning> still passes cleanly
    qwen3_ok = f"<think>internal notes</think>\n{perfect}"
    res_qwen3 = task.verify(prob.prompt, qwen3_ok, prob.metadata)
    assert res_qwen3.passed is True
    assert res_qwen3.score == 1.0

    # Checksum & net total mismatch -> partial credit, failed
    bad_exp = dict(exp)
    bad_exp["net_total_cents"] = int(exp["net_total_cents"]) + 500
    bad_exp["checksum"] = (int(exp["checksum"]) + 1) % 97
    partial = f"<reasoning>Calc.</reasoning>\n<json>{json.dumps(bad_exp)}</json>"
    res_partial = task.verify(prob.prompt, partial, prob.metadata)
    assert res_partial.passed is False
    assert 0.5 < res_partial.score < 0.85
    assert res_partial.reason in ("net_total_mismatch", "checksum_mismatch")

    # Markdown code fence penalty
    fenced = f"<reasoning>Calc.</reasoning>\n```json\n<json>{json.dumps(exp)}</json>\n```"
    res_fenced = task.verify(prob.prompt, fenced, prob.metadata)
    assert res_fenced.score < 1.0
    assert "format_violation" in res_fenced.details["failures"]

    # Completely malformed output -> 0.0
    res_bad = task.verify(prob.prompt, "I cannot parse this", prob.metadata)
    assert res_bad.passed is False
    assert res_bad.score == 0.0
    assert res_bad.reason == "json_parse_error"


def test_json_extract_programmatic_and_llm_mutations() -> None:
    task = JsonExtractTask()
    seed = task.get_seeds()[0]
    rng = random.Random(123)

    mutated = task.mutate_programmatically(
        seed,
        "Add cancelled distractor items and vary tax-exempt discount arithmetic",
        rng,
        "mut_01",
    )
    assert mutated.id == "mut_01"
    assert mutated.source_seed_id == seed.id
    res = task.verify(
        mutated.prompt,
        f"<reasoning>ok</reasoning>\n<json>{json.dumps(mutated.metadata['expected'])}</json>",
        mutated.metadata,
    )
    assert res.passed is True
    assert res.score == 1.0

    llm_raw = json.dumps(
        {
            "category": "FIN",
            "items": [
                {"name": "Ledger Core", "qty": 2, "unit_cents": 5000, "cancelled": False},
                {"name": "Void Item", "qty": 1, "unit_cents": 1000, "cancelled": True},
            ],
            "discount_pct": 10,
            "flat_discount_cents": 200,
            "tax_exempt": True,
            "tax_pct": 10,
            "vip_account": True,
        }
    )
    parsed = task.parse_mutated_problem(llm_raw, seed, "mut_llm_01")
    assert parsed is not None
    assert parsed.metadata["expected"]["summary_code"] == "FIN-01"
    # 2*5000 = 10000; 10% off = 9000; -200 = 8800; tax_exempt=True
    assert parsed.metadata["expected"]["net_total_cents"] == 8800
    assert "has-void" in parsed.metadata["expected"]["tags"]
    assert task.parse_mutated_problem("not valid json", seed, "bad") is None


def test_python_code_sandbox_and_timeout() -> None:
    task = PythonCodeTask()
    seeds = task.get_seeds()
    holdout = task.get_holdout()
    assert len(seeds) >= 8
    assert len(holdout) >= 8

    # First holdout problem is compact_ranges
    prob = holdout[0]
    assert prob.metadata["entry_point"] == "compact_ranges"

    good_code = (
        "<reasoning>Sort deduplicated integers and emit a..b runs.</reasoning>\n"
        "<code>\n"
        "def compact_ranges(nums):\n"
        "    if not nums:\n"
        "        return []\n"
        "    s = sorted(set(nums))\n"
        "    out = []\n"
        "    start = prev = s[0]\n"
        "    for x in s[1:]:\n"
        "        if x == prev + 1:\n"
        "            prev = x\n"
        "        else:\n"
        "            out.append(f'{start}..{prev}' if start != prev else str(start))\n"
        "            start = prev = x\n"
        "    out.append(f'{start}..{prev}' if start != prev else str(start))\n"
        "    return out\n"
        "</code>"
    )
    res_ok = task.verify(prob.prompt, good_code, prob.metadata)
    assert res_ok.passed is True
    assert res_ok.score == 1.0

    # Infinite loop must be killed cleanly by 2s timeout
    loop_code = (
        "<reasoning>hang</reasoning>\n"
        "<code>\n"
        "def compact_ranges(nums):\n"
        "    while True:\n"
        "        pass\n"
        "</code>"
    )
    res_timeout = task.verify(prob.prompt, loop_code, prob.metadata)
    assert res_timeout.passed is False
    assert res_timeout.reason == "timeout"

    # LLM mutation validation rejects buggy reference_solution
    bad_llm = json.dumps(
        {
            "entry_point": "add_one",
            "prompt": "Implement add_one(x).",
            "reference_solution": "def add_one(x):\n    return x - 1",
            "test_cases": [{"args": [2], "expected": 3}],
        }
    )
    assert task.parse_mutated_problem(bad_llm, seeds[0], "bad_code") is None

    good_llm = json.dumps(
        {
            "entry_point": "add_one",
            "prompt": "Implement add_one(x).",
            "reference_solution": "def add_one(x):\n    return x + 1",
            "test_cases": [{"args": [2], "expected": 3}],
        }
    )
    parsed = task.parse_mutated_problem(good_llm, seeds[0], "good_code")
    assert parsed is not None
    assert parsed.metadata["entry_point"] == "add_one"
