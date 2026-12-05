"""TaskSpec: Pure-Python Function Synthesis with Isolated Subprocess Sandbox."""

from __future__ import annotations

import ast
import json
import random
import re
import subprocess
import sys
from typing import Any

from evolft.types import Problem, VerifyResult

_SYSTEM_PROMPT = (
    "You are an expert Python algorithm engineer.\n"
    "Output MUST contain ONLY two XML sections in exact order:\n"
    "<reasoning>brief algorithm & edge-case plan</reasoning>\n"
    "<code>pure Python 3 implementation defining the requested function</code>\n"
    "Do NOT use markdown fences (no ```python) and do NOT output anything outside those tags. "
    "Use only the Python standard library."
)

_HARNESS_TEMPLATE = r"""
import json, sys

namespace = {}
code = sys.stdin.read()
exec(compile(code, "<candidate>", "exec"), namespace)
fn = namespace.get(__ENTRY_POINT__)
if not callable(fn):
    print(json.dumps({"error": "missing_entry_point", "passed": 0, "total": __TOTAL__}))
    sys.exit(0)

cases = json.loads(__CASES_JSON__)
passed = 0
first_err = ""
for idx, case in enumerate(cases):
    try:
        res = fn(*case["args"])
        if res == case["expected"]:
            passed += 1
        elif not first_err:
            first_err = f"case_{idx}_mismatch"
    except Exception as exc:
        if not first_err:
            first_err = f"case_{idx}_{type(exc).__name__}"

print(json.dumps({"error": first_err, "passed": passed, "total": len(cases)}))
"""


def _strip_optional_qwen_think(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("<think>") and "<code>" in stripped:
        idx = stripped.find("</think>")
        if idx != -1:
            return stripped[idx + len("</think>") :].strip()
    return stripped


def _extract_code_parts(completion: str) -> tuple[bool, str | None]:
    text = _strip_optional_qwen_think(completion)
    has_fence = "```" in text
    strict_match = re.fullmatch(
        r"<reasoning>(.*?)</reasoning>\s*<code>(.*?)</code>",
        text,
        flags=re.DOTALL,
    )
    if strict_match and not has_fence:
        return True, strict_match.group(2).strip()

    code_match = re.search(r"<code>(.*?)</code>", text, flags=re.DOTALL)
    if code_match:
        return False, code_match.group(1).strip()

    fence_match = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence_match:
        return False, fence_match.group(1).strip()

    if "def " in text:
        return False, text
    return False, None


def _has_entry_point_ast(code: str, entry_point: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(
        isinstance(node, ast.FunctionDef) and node.name == entry_point
        for node in tree.body
    )


def _run_in_sandbox(
    code: str,
    entry_point: str,
    test_cases: list[dict[str, Any]],
    timeout_sec: float = 2.0,
) -> tuple[int, int, str]:
    harness = (
        _HARNESS_TEMPLATE.replace("__ENTRY_POINT__", repr(entry_point))
        .replace("__TOTAL__", str(len(test_cases)))
        .replace("__CASES_JSON__", repr(json.dumps(test_cases)))
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            input=code,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 0, len(test_cases), "timeout"

    if proc.returncode != 0:
        return 0, len(test_cases), "runtime_error"

    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        return (
            int(payload.get("passed", 0)),
            int(payload.get("total", len(test_cases))),
            str(payload.get("error", "")),
        )
    except (IndexError, ValueError, json.JSONDecodeError, KeyError):
        return 0, len(test_cases), "harness_parse_error"


def _make_problem(
    problem_id: str,
    entry_point: str,
    prompt: str,
    test_cases: list[dict[str, Any]],
    variant_spec: dict[str, Any] | None = None,
    source_seed_id: str | None = None,
) -> Problem:
    return Problem(
        id=problem_id,
        prompt=prompt,
        metadata={
            "entry_point": entry_point,
            "test_cases": test_cases,
            "variant_spec": variant_spec or {},
        },
        source_seed_id=source_seed_id,
    )


class PythonCodeTask:
    """Pure-Python function synthesis verified via isolated subprocess tests."""

    name = "python_code"
    description = (
        "Algorithmic Python function synthesis into <reasoning> + <code>, "
        "verified by isolated subprocess execution against deterministic edge-case tests."
    )
    system_prompt = _SYSTEM_PROMPT

    def __init__(self) -> None:
        self._seeds = self._make_seeds()
        self._holdout = self._make_holdout()

    def get_seeds(self) -> list[Problem]:
        return [Problem.from_dict(p.to_dict()) for p in self._seeds]

    def get_holdout(self) -> list[Problem]:
        return [Problem.from_dict(p.to_dict()) for p in self._holdout]

    def verify(
        self, prompt: str, completion: str, metadata: dict[str, Any]
    ) -> VerifyResult:
        del prompt
        entry_point = str(metadata["entry_point"])
        test_cases = list(metadata["test_cases"])

        strict_fmt, code = _extract_code_parts(completion)
        score = 0.15 if strict_fmt else 0.0
        reason = "" if strict_fmt else "format_violation"

        if not code:
            return VerifyResult(passed=False, score=score, reason="missing_code")

        if not _has_entry_point_ast(code, entry_point):
            return VerifyResult(
                passed=False,
                score=score,
                reason="syntax_or_missing_entry_point",
            )
        score += 0.15

        passed_cases, total_cases, err = _run_in_sandbox(code, entry_point, test_cases)
        ratio = (passed_cases / total_cases) if total_cases > 0 else 0.0
        score = round(min(1.0, score + 0.70 * ratio), 4)
        passed = score >= 0.90
        if passed:
            final_reason = "passed"
        elif err:
            final_reason = err
        else:
            final_reason = reason or "test_failure"

        return VerifyResult(
            passed=passed,
            score=score,
            reason=final_reason,
            details={"passed_cases": passed_cases, "total_cases": total_cases},
        )

    def mutate_programmatically(
        self, seed: Problem, instruction: str, rng: random.Random, new_id: str
    ) -> Problem:
        del instruction
        spec = dict(seed.metadata.get("variant_spec", {}))
        kind = spec.get("kind")

        # Parameterized verifiable mutations for numeric/threshold algorithms
        if kind == "sliding_rate_limit":
            limit = rng.choice([2, 3, 4])
            window = rng.choice([5, 10, 12])
            timestamps = sorted([rng.randint(0, 20) for _ in range(8)])

            def ref_rate(ts: list[int], lim: int, win: int) -> list[bool]:
                kept: list[int] = []
                out: list[bool] = []
                for t in ts:
                    kept = [x for x in kept if t - x < win]
                    if len(kept) < lim:
                        kept.append(t)
                        out.append(True)
                    else:
                        out.append(False)
                return out

            cases = [
                {"args": [[], limit, window], "expected": []},
                {"args": [timestamps, limit, window], "expected": ref_rate(timestamps, limit, window)},
                {
                    "args": [[0, 0, 0, window - 1, window, window], limit, window],
                    "expected": ref_rate([0, 0, 0, window - 1, window, window], limit, window),
                },
            ]
            prompt = (
                "Implement `allow_requests(timestamps: list[int], limit: int, window: int) -> list[bool]`.\n"
                "Input timestamps are non-decreasing integer seconds. A request at time `t` is allowed "
                "iff strictly fewer than `limit` previously ALLOWED requests occurred in `(t - window, t]`. "
                "Return the boolean decision per request."
            )
            return _make_problem(
                new_id, "allow_requests", prompt, cases, variant_spec=spec, source_seed_id=seed.id
            )

        if kind == "merge_weighted_intervals":
            gap = rng.choice([0, 1])

            def ref_merge(intervals: list[list[int]], max_gap: int) -> list[list[int]]:
                if not intervals:
                    return []
                sorted_ivs = sorted(intervals, key=lambda x: (x[0], x[1]))
                merged: list[list[int]] = [list(sorted_ivs[0])]
                for s, e, w in sorted_ivs[1:]:
                    if s <= merged[-1][1] + max_gap:
                        merged[-1][1] = max(merged[-1][1], e)
                        merged[-1][2] += w
                    else:
                        merged.append([s, e, w])
                return merged

            raw_ivs = [
                [rng.randint(0, 10), rng.randint(10, 18), rng.randint(1, 5)]
                for _ in range(4)
            ]
            raw_ivs = [[min(a, b), max(a, b) + 1, w] for a, b, w in raw_ivs]
            cases = [
                {"args": [[], gap], "expected": []},
                {"args": [raw_ivs, gap], "expected": ref_merge(raw_ivs, gap)},
                {
                    "args": [[[1, 3, 2], [3 + gap, 6, 4], [10, 12, 5]], gap],
                    "expected": ref_merge([[1, 3, 2], [3 + gap, 6, 4], [10, 12, 5]], gap),
                },
            ]
            prompt = (
                "Implement `merge_weighted_intervals(intervals: list[list[int]], max_gap: int) -> list[list[int]]`.\n"
                "Each interval is `[start, end, weight]` (`start <= end`). Sort by `(start, end)` and merge "
                "adjacent intervals whenever `next_start <= current_end + max_gap`, summing their weights."
            )
            return _make_problem(
                new_id,
                "merge_weighted_intervals",
                prompt,
                cases,
                variant_spec=spec,
                source_seed_id=seed.id,
            )

        # Fallback: clone seed with shuffled extra test order / new problem id
        cloned_cases = list(seed.metadata["test_cases"])
        if len(cloned_cases) > 1:
            rng.shuffle(cloned_cases)
        return _make_problem(
            new_id,
            str(seed.metadata["entry_point"]),
            seed.prompt,
            cloned_cases,
            variant_spec=spec,
            source_seed_id=seed.id,
        )

    def parse_mutated_problem(
        self, raw_text: str, seed: Problem, new_id: str
    ) -> Problem | None:
        match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None

        entry_point = str(data.get("entry_point", "")).strip()
        prompt = str(data.get("prompt", "")).strip()
        ref_code = str(data.get("reference_solution", "")).strip()
        test_cases = data.get("test_cases")
        if (
            not entry_point
            or not entry_point.isidentifier()
            or not prompt
            or not ref_code
            or not isinstance(test_cases, list)
            or not test_cases
        ):
            return None

        if not _has_entry_point_ast(ref_code, entry_point):
            return None
        passed, total, _ = _run_in_sandbox(ref_code, entry_point, test_cases)
        if total == 0 or passed != total:
            return None

        return _make_problem(
            new_id,
            entry_point,
            prompt,
            test_cases,
            source_seed_id=seed.id,
        )

    @staticmethod
    def _make_seeds() -> list[Problem]:
        return [
            _make_problem(
                "code_seed_01",
                "merge_weighted_intervals",
                (
                    "Implement `merge_weighted_intervals(intervals: list[list[int]], max_gap: int) -> list[list[int]]`.\n"
                    "Each interval is `[start, end, weight]`. Sort by `(start, end)` and merge "
                    "whenever `next_start <= current_end + max_gap`, summing weights."
                ),
                [
                    {"args": [[], 0], "expected": []},
                    {"args": [[[1, 3, 2], [3, 5, 4], [7, 9, 1]], 0], "expected": [[1, 5, 6], [7, 9, 1]]},
                    {"args": [[[5, 8, 3], [1, 3, 2], [4, 5, 1]], 1], "expected": [[1, 8, 6]]},
                    {"args": [[[1, 2, 10], [4, 5, 20]], 1], "expected": [[1, 2, 10], [4, 5, 20]]},
                ],
                variant_spec={"kind": "merge_weighted_intervals"},
            ),
            _make_problem(
                "code_seed_02",
                "allow_requests",
                (
                    "Implement `allow_requests(timestamps: list[int], limit: int, window: int) -> list[bool]`.\n"
                    "Input timestamps are non-decreasing integers. Allow request at `t` iff fewer than "
                    "`limit` previously ALLOWED requests fall in `(t - window, t]`."
                ),
                [
                    {"args": [[], 2, 5], "expected": []},
                    {"args": [[1, 2, 3, 6, 7], 2, 5], "expected": [True, True, False, True, True]},
                    {"args": [[0, 0, 0, 5], 2, 5], "expected": [True, True, False, True]},
                    {"args": [[1, 1, 2, 2], 1, 10], "expected": [True, False, False, False]},
                ],
                variant_spec={"kind": "sliding_rate_limit"},
            ),
            _make_problem(
                "code_seed_03",
                "escape_rle_encode",
                (
                    "Implement `escape_rle_encode(text: str) -> str`.\n"
                    "Compress runs of identical characters into `<count><char>` ONLY when `count >= 3`; "
                    "otherwise emit the characters literally. Wait: to keep digits unambiguous, "
                    "prefix every digit or backslash in literal/char position with `\\\\`? NO — simpler exact rule: "
                    "output `<char>:<count>` when run length >= 3, else literal `<char>` repeated `count` times, "
                    "joining tokens with no delimiter. Escape literal `:` as `\\\\:` and `\\\\` as `\\\\\\\\`."
                ),
                [
                    {"args": [""], "expected": ""},
                    {"args": ["aaabbc"], "expected": "a:3bbc"},
                    {"args": [":::a"], "expected": "\\::3a"},
                    {"args": ["\\\\\\"], "expected": "\\\\\\\\:3"},
                ],
            ),
            _make_problem(
                "code_seed_04",
                "sort_semver",
                (
                    "Implement `sort_semver(versions: list[str]) -> list[str]`.\n"
                    "Versions have format `MAJOR.MINOR.PATCH` or `MAJOR.MINOR.PATCH-PRE` where `PRE` is optional. "
                    "Stable versions (`no -PRE`) sort AFTER prereleases with the same `MAJOR.MINOR.PATCH`. "
                    "Numeric prerelease identifiers sort numerically; alphanumeric ones lexicographically. "
                    "Return a new list in ascending semantic-version order."
                ),
                [
                    {"args": [[]], "expected": []},
                    {
                        "args": [["1.0.0", "1.0.0-alpha.2", "1.0.0-alpha.10", "1.0.0-alpha"]],
                        "expected": ["1.0.0-alpha", "1.0.0-alpha.2", "1.0.0-alpha.10", "1.0.0"],
                    },
                    {"args": [["2.1.0", "1.10.0", "1.2.9"]], "expected": ["1.2.9", "1.10.0", "2.1.0"]},
                ],
            ),
            _make_problem(
                "code_seed_05",
                "reconcile_ledger",
                (
                    "Implement `reconcile_ledger(entries: list[dict]) -> dict[str, int]`.\n"
                    "Each entry is `{'account': str, 'amount': int, 'void': bool}`. Ignore entries with "
                    "`void=True`. Sum `amount` per account, drop accounts whose final balance is `0`, and return "
                    "a dict sorted by account name."
                ),
                [
                    {"args": [[]], "expected": {}},
                    {
                        "args": [[
                            {"account": "b", "amount": 100, "void": False},
                            {"account": "a", "amount": 50, "void": False},
                            {"account": "a", "amount": -50, "void": False},
                            {"account": "b", "amount": 999, "void": True},
                        ]],
                        "expected": {"b": 100},
                    },
                    {
                        "args": [[
                            {"account": "z", "amount": -20, "void": False},
                            {"account": "c", "amount": 30, "void": False},
                        ]],
                        "expected": {"c": 30, "z": -20},
                    },
                ],
            ),
            _make_problem(
                "code_seed_06",
                "balanced_brackets_depth",
                (
                    "Implement `balanced_brackets_depth(s: str) -> int`.\n"
                    "Validate matching `()`, `[]`, `{}` while ignoring characters inside single/double quotes "
                    "(quotes do not nest; `\\` escapes the next char inside quotes). Return maximum nesting depth "
                    "if valid, or `-1` if unbalanced or unclosed quote."
                ),
                [
                    {"args": [""], "expected": 0},
                    {"args": ["({[]})"], "expected": 3},
                    {"args": ["(\")[\"]"], "expected": 1},
                    {"args": ["([)]"], "expected": -1},
                    {"args": ["(\"unclosed)"], "expected": -1},
                ],
            ),
            _make_problem(
                "code_seed_07",
                "top_k_frequent_tiebreak",
                (
                    "Implement `top_k_frequent_tiebreak(words: list[str], k: int) -> list[str]`.\n"
                    "Return the `k` most frequent case-insensitive lowercased words. Break frequency ties "
                    "alphabetically ascending. Return `[]` if `k <= 0` or `words` is empty."
                ),
                [
                    {"args": [[], 3], "expected": []},
                    {"args": [["Go", "go", "Rust", "rust", "Ada"], 2], "expected": ["go", "rust"]},
                    {"args": [["b", "a", "c"], 2], "expected": ["a", "b"]},
                    {"args": [["x"], 0], "expected": []},
                ],
            ),
            _make_problem(
                "code_seed_08",
                "evaluate_rpn",
                (
                    "Implement `evaluate_rpn(tokens: list[str]) -> int`.\n"
                    "Evaluate Reverse Polish Notation with `+`, `-`, `*`, `/` where division truncates toward zero "
                    "(like C/Python `int(a / b)`). Raise `ValueError`? NO — return `0` if `tokens` is empty."
                ),
                [
                    {"args": [[]], "expected": 0},
                    {"args": [["2", "1", "+", "3", "*"]], "expected": 9},
                    {"args": [["6", "-132", "/"]], "expected": 0},
                    {"args": [["10", "6", "9", "3", "+", "-11", "*", "/", "*", "17", "+", "5", "+"]], "expected": 22},
                ],
            ),
        ]

    @staticmethod
    def _make_holdout() -> list[Problem]:
        return [
            _make_problem(
                "code_hold_01",
                "compact_ranges",
                (
                    "Implement `compact_ranges(nums: list[int]) -> list[str]`.\n"
                    "Deduplicate and sort `nums`, then group consecutive integers into `'a..b'` if length >= 2, "
                    "else `'a'`."
                ),
                [
                    {"args": [[]], "expected": []},
                    {"args": [[5, 3, 4, 3, 1, 9, 10]], "expected": ["1", "3..5", "9..10"]},
                    {"args": [[-2, -1, 0, 5]], "expected": ["-2..0", "5"]},
                ],
            ),
            _make_problem(
                "code_hold_02",
                "longest_unique_window",
                (
                    "Implement `longest_unique_window(s: str) -> int`.\n"
                    "Return the length of the longest contiguous substring with no repeated characters."
                ),
                [
                    {"args": [""], "expected": 0},
                    {"args": ["abcabcbb"], "expected": 3},
                    {"args": ["bbbbb"], "expected": 1},
                    {"args": ["dvdf"], "expected": 3},
                ],
            ),
            _make_problem(
                "code_hold_03",
                "parse_kv_query",
                (
                    "Implement `parse_kv_query(qs: str) -> dict[str, list[str]]`.\n"
                    "Split `qs` on `&` (ignore empty segments), split each segment on the FIRST `=` "
                    "(missing `=` gives value `''`). Collect values per key in appearance order."
                ),
                [
                    {"args": [""], "expected": {}},
                    {"args": ["a=1&b=&a=2=3&&flag"], "expected": {"a": ["1", "2=3"], "b": [""], "flag": [""]}},
                ],
            ),
            _make_problem(
                "code_hold_04",
                "matrix_spiral",
                (
                    "Implement `matrix_spiral(mat: list[list[int]]) -> list[int]`.\n"
                    "Return elements of `mat` in clockwise spiral order. Handle empty matrix and 1-row/1-col matrices."
                ),
                [
                    {"args": [[]], "expected": []},
                    {"args": [[[1, 2, 3], [4, 5, 6], [7, 8, 9]]], "expected": [1, 2, 3, 6, 9, 8, 7, 4, 5]},
                    {"args": [[[1], [2], [3]]], "expected": [1, 2, 3]},
                ],
            ),
            _make_problem(
                "code_hold_05",
                "min_meeting_rooms",
                (
                    "Implement `min_meeting_rooms(intervals: list[list[int]]) -> int`.\n"
                    "Each interval is `[start, end)` (half-open, so `[0, 5)` and `[5, 10)` do NOT conflict). "
                    "Return minimum rooms needed."
                ),
                [
                    {"args": [[]], "expected": 0},
                    {"args": [[[0, 30], [5, 10], [15, 20]]], "expected": 2},
                    {"args": [[[0, 5], [5, 10], [10, 15]]], "expected": 1},
                    {"args": [[[1, 5], [2, 6], [3, 7]]], "expected": 3},
                ],
            ),
            _make_problem(
                "code_hold_06",
                "flatten_nested_dicts",
                (
                    "Implement `flatten_nested_dicts(obj: dict) -> dict[str, object]`.\n"
                    "Flatten nested `dict` keys using `.` separator (empty nested dicts should be omitted)."
                ),
                [
                    {"args": [{}], "expected": {}},
                    {"args": [{"a": {"b": 1, "c": {"d": 2}}, "e": {}, "f": [1, 2]}], "expected": {"a.b": 1, "a.c.d": 2, "f": [1, 2]}},
                ],
            ),
            _make_problem(
                "code_hold_07",
                "canonical_path",
                (
                    "Implement `canonical_path(path: str) -> str`.\n"
                    "Normalize Unix path: collapse multiple `/`, resolve `.` and `..` without going above `/`, "
                    "strip trailing `/` unless root `'/'`."
                ),
                [
                    {"args": ["/home//foo/"], "expected": "/home/foo"},
                    {"args": ["/../"], "expected": "/"},
                    {"args": ["/a/./b/../../c/"], "expected": "/c"},
                ],
            ),
            _make_problem(
                "code_hold_08",
                "group_anagrams_sorted",
                (
                    "Implement `group_anagrams_sorted(words: list[str]) -> list[list[str]]`.\n"
                    "Group anagrams (case-sensitive), sort words inside each group lexicographically, "
                    "and sort groups by `( -len(group), group[0] )`."
                ),
                [
                    {"args": [[]], "expected": []},
                    {
                        "args": [["eat", "tea", "tan", "ate", "nat", "bat"]],
                        "expected": [["ate", "eat", "tea"], ["nat", "tan"], ["bat"]],
                    },
                ],
            ),
        ]
