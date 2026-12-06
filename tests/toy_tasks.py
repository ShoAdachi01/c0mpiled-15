"""A tiny verifiable task for exercising the training loop without a GPU or simulator."""

from __future__ import annotations

import re
from typing import Any

from evolft.types import Problem, VerifyResult

_PROMPT = "Add {a} and {b}. Reply as <answer>N</answer>."


def _problem(problem_id: str, a: int, b: int) -> Problem:
    return Problem(problem_id, _PROMPT.format(a=a, b=b), metadata={"expected": a + b})


class ArithmeticTask:
    name = "arithmetic"
    description = "Add two integers; exact-match verification."
    system_prompt = "Answer with <answer>N</answer> only."

    def get_seeds(self) -> list[Problem]:
        return [_problem(f"seed_{i:02d}", 17 * i + 3, 29 * i + 11) for i in range(12)]

    def get_holdout(self) -> list[Problem]:
        return [_problem(f"hold_{i:02d}", 31 * i + 7, 13 * i + 5) for i in range(12)]

    def verify(self, prompt: str, completion: str, metadata: dict[str, Any]) -> VerifyResult:
        del prompt
        match = re.search(r"<answer>\s*(-?\d+)\s*</answer>", completion)
        if match is None:
            return VerifyResult(False, 0.0, "missing <answer>")
        if int(match.group(1)) != int(metadata["expected"]):
            return VerifyResult(False, 0.3, "wrong sum")
        return VerifyResult(True, 1.0, "ok")

    def mock_completion(self, prompt: str, metadata: dict[str, Any] | None, correct: bool) -> str:
        a, b = (int(x) for x in re.findall(r"-?\d+", prompt)[:2])
        total = a + b if correct else a + b + 1
        return f"<answer>{total}</answer>"
