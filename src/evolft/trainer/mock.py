"""Fast deterministic CPU trainer for tests, dry runs, and local UI demos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evolft.trainer.base import (
    BaseTrainer,
    RolloutTracker,
    _extract_sft_pairs,
    compute_rollback_schedule,
    filter_informative_rollouts,
)
from evolft.types import Problem, RolloutRecord, RunConfig, TaskSpec


class MockTrainer(BaseTrainer):
    """Fast deterministic CPU trainer for tests, dry runs, and local UI demos."""

    def __init__(
        self,
        config: RunConfig,
        initial_skill: float = 0.35,
        step_deltas: list[float] | None = None,
    ) -> None:
        self.config = config
        self.skill = float(initial_skill)
        self._step_deltas = list(step_deltas) if step_deltas is not None else []
        self._step_cursor = 0
        self._task_hint: TaskSpec | None = None
        self._sample_nonce = 0
        self.last_sft_examples: int = 0
        self.last_effective_lr: float = float(config.learning_rate)
        self.last_effective_kl_beta: float = float(config.kl_beta)

    def bind_task(self, task: TaskSpec) -> None:
        """Bind active TaskSpec so MockTrainer can synthesize valid domain answers."""
        self._task_hint = task

    def load_or_init(self, champion_adapter_path: str | None = None) -> None:
        if champion_adapter_path:
            adapter_file = Path(champion_adapter_path) / "mock_adapter.json"
            if adapter_file.exists():
                payload = json.loads(adapter_file.read_text(encoding="utf-8"))
                self.skill = float(payload.get("skill", self.skill))

    def snapshot_champion(self) -> float:
        return self.skill

    def restore_champion(self, snapshot: float) -> None:
        self.skill = float(snapshot)

    def blend_adapters(
        self,
        champion_snapshot: Any,
        challenger_snapshot: Any,
        alpha: float,
    ) -> None:
        self.skill = float(
            (1.0 - alpha) * float(champion_snapshot) + alpha * float(challenger_snapshot)
        )

    def train_sft_bridge(
        self,
        task: TaskSpec,
        golden_examples: list[Any],
        max_steps: int = 4,
        learning_rate: float | None = None,
    ) -> int:
        del task, max_steps, learning_rate
        valid = _extract_sft_pairs(golden_examples)
        self.last_sft_examples = len(valid)
        if valid and not self._step_deltas:
            self.skill = min(1.0, self.skill + 0.02 * min(2, len(valid)))
        return len(valid)

    def save_adapter(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        (path / "mock_adapter.json").write_text(
            json.dumps({"skill": round(self.skill, 4)}, indent=2) + "\n",
            encoding="utf-8",
        )

    def _deterministic_pass_prob(self, key_text: str, temperature: float) -> float:
        digest = sum((idx + 1) * ord(ch) for idx, ch in enumerate(key_text[:160]))
        difficulty = ((digest % 100) / 100.0) * 0.65 + 0.15  # in [0.15, 0.80)
        if temperature > 0.0:
            jitter = ((digest % 17) - 8) * 0.02
            return max(0.0, min(1.0, self.skill - difficulty + 0.35 + jitter))
        return max(0.0, min(1.0, self.skill - difficulty + 0.35))

    def _synthesize_completion(
        self, prompt_text: str, correct: bool, metadata: dict[str, Any] | None = None
    ) -> str:
        # Handle python_code prompts vs json_extract prompts cleanly
        if "Implement `" in prompt_text or (
            self._task_hint and self._task_hint.name == "python_code"
        ):
            fn_name = "solution"
            for token in prompt_text.split("`"):
                if "(" in token:
                    fn_name = token.split("(", 1)[0].strip()
                    break
            if correct:
                # Emit clean reference solutions for built-in mock simulation
                body = self._mock_python_impl(fn_name)
                return f"<reasoning>Handle edge cases and implement {fn_name}.</reasoning>\n<code>{body}</code>"
            return (
                f"<reasoning>Draft attempt.</reasoning>\n"
                f"<code>def {fn_name}(*args, **kwargs):\n    return None\n</code>"
            )

        if metadata and "expected" in metadata:
            exp = dict(metadata["expected"])
            if not correct:
                exp["net_total_cents"] = int(exp["net_total_cents"]) + 137
                exp["checksum"] = int(exp["checksum"]) + 1
            return (
                f"<reasoning>Computed active items, discounts, tax, and checksum.</reasoning>\n"
                f"<json>{json.dumps(exp)}</json>"
            )

        # Infer expected answer directly from json_extract prompt text for deterministic eval
        parsed = self._solve_json_extract_prompt(prompt_text)
        if parsed is not None:
            if not correct:
                parsed["net_total_cents"] = int(parsed["net_total_cents"]) + 137
                parsed["checksum"] = (int(parsed["checksum"]) + 1) % 100
            return (
                f"<reasoning>Evaluated line items and ledger rules.</reasoning>\n"
                f"<json>{json.dumps(parsed)}</json>"
            )

        return "<reasoning>Simulated output.</reasoning>\n<json>{}</json>"

    @staticmethod
    def _mock_python_impl(fn_name: str) -> str:
        impls = {
            "compact_ranges": (
                "def compact_ranges(nums):\n"
                "    if not nums: return []\n"
                "    s = sorted(set(nums))\n"
                "    out = []\n"
                "    start = prev = s[0]\n"
                "    for x in s[1:]:\n"
                "        if x == prev + 1: prev = x\n"
                "        else:\n"
                "            out.append(f'{start}..{prev}' if start != prev else str(start))\n"
                "            start = prev = x\n"
                "    out.append(f'{start}..{prev}' if start != prev else str(start))\n"
                "    return out"
            ),
            "longest_unique_window": (
                "def longest_unique_window(s):\n"
                "    seen = {}\n"
                "    left = best = 0\n"
                "    for right, ch in enumerate(s):\n"
                "        if ch in seen and seen[ch] >= left: left = seen[ch] + 1\n"
                "        seen[ch] = right\n"
                "        best = max(best, right - left + 1)\n"
                "    return best"
            ),
            "parse_kv_query": (
                "def parse_kv_query(qs):\n"
                "    out = {}\n"
                "    for seg in qs.split('&'):\n"
                "        if not seg: continue\n"
                "        if '=' in seg: k, v = seg.split('=', 1)\n"
                "        else: k, v = seg, ''\n"
                "        out.setdefault(k, []).append(v)\n"
                "    return out"
            ),
            "matrix_spiral": (
                "def matrix_spiral(mat):\n"
                "    if not mat or not mat[0]: return []\n"
                "    res = []\n"
                "    top, bottom, left, right = 0, len(mat)-1, 0, len(mat[0])-1\n"
                "    while top <= bottom and left <= right:\n"
                "        for c in range(left, right+1): res.append(mat[top][c])\n"
                "        top += 1\n"
                "        for r in range(top, bottom+1): res.append(mat[r][right])\n"
                "        right -= 1\n"
                "        if top <= bottom:\n"
                "            for c in range(right, left-1, -1): res.append(mat[bottom][c])\n"
                "            bottom -= 1\n"
                "        if left <= right:\n"
                "            for r in range(bottom, top-1, -1): res.append(mat[r][left])\n"
                "            left += 1\n"
                "    return res"
            ),
            "min_meeting_rooms": (
                "def min_meeting_rooms(intervals):\n"
                "    import heapq\n"
                "    if not intervals: return 0\n"
                "    intervals = sorted(intervals)\n"
                "    heap = []\n"
                "    for s, e in intervals:\n"
                "        if heap and heap[0] <= s: heapq.heappop(heap)\n"
                "        heapq.heappush(heap, e)\n"
                "    return len(heap)"
            ),
            "flatten_nested_dicts": (
                "def flatten_nested_dicts(obj, prefix=''):\n"
                "    out = {}\n"
                "    for k, v in obj.items():\n"
                "        key = f'{prefix}.{k}' if prefix else k\n"
                "        if isinstance(v, dict):\n"
                "            out.update(flatten_nested_dicts(v, key))\n"
                "        else:\n"
                "            out[key] = v\n"
                "    return out"
            ),
            "canonical_path": (
                "def canonical_path(path):\n"
                "    stack = []\n"
                "    for part in path.split('/'):\n"
                "        if not part or part == '.': continue\n"
                "        if part == '..':\n"
                "            if stack: stack.pop()\n"
                "        else: stack.append(part)\n"
                "    return '/' + '/'.join(stack)"
            ),
            "group_anagrams_sorted": (
                "def group_anagrams_sorted(words):\n"
                "    groups = {}\n"
                "    for w in words:\n"
                "        groups.setdefault(''.join(sorted(w)), []).append(w)\n"
                "    res = [sorted(g) for g in groups.values()]\n"
                "    res.sort(key=lambda g: (-len(g), g[0]))\n"
                "    return res"
            ),
            "merge_weighted_intervals": (
                "def merge_weighted_intervals(intervals, max_gap):\n"
                "    if not intervals: return []\n"
                "    ivs = sorted(intervals, key=lambda x: (x[0], x[1]))\n"
                "    merged = [list(ivs[0])]\n"
                "    for s, e, w in ivs[1:]:\n"
                "        if s <= merged[-1][1] + max_gap:\n"
                "            merged[-1][1] = max(merged[-1][1], e)\n"
                "            merged[-1][2] += w\n"
                "        else: merged.append([s, e, w])\n"
                "    return merged"
            ),
            "allow_requests": (
                "def allow_requests(timestamps, limit, window):\n"
                "    kept, out = [], []\n"
                "    for t in timestamps:\n"
                "        kept = [x for x in kept if t - x < window]\n"
                "        if len(kept) < limit:\n"
                "            kept.append(t); out.append(True)\n"
                "        else: out.append(False)\n"
                "    return out"
            ),
        }
        return impls.get(fn_name, f"def {fn_name}(*args, **kwargs):\n    return None")

    @staticmethod
    def _solve_json_extract_prompt(prompt: str) -> dict[str, Any] | None:
        if "Department Category:" not in prompt:
            return None
        import re

        cat_m = re.search(r"Department Category:\s*(\w+)", prompt)
        if not cat_m:
            return None
        category = cat_m.group(1)

        items = re.findall(
            r"qty=(\d+)\s*\|\s*unit_price=(\d+)\s*cents\s*\|\s*status=(ACTIVE|CANCELLED)",
            prompt,
        )
        active_cnt = sum(1 for _, _, st in items if st == "ACTIVE")
        has_void = any(st == "CANCELLED" for _, _, st in items)
        subtotal = sum(int(q) * int(u) for q, u, st in items if st == "ACTIVE")

        pct_m = re.search(r"Percentage discount on active subtotal:\s*(\d+)%", prompt)
        flat_m = re.search(r"Flat coupon discount.*?:\s*(\d+)\s*cents", prompt)
        tax_ex_m = re.search(r"Tax exempt:\s*(YES|NO)\s*\(if NO, apply\s*(\d+)%", prompt)

        disc_pct = int(pct_m.group(1)) if pct_m else 0
        flat_disc = int(flat_m.group(1)) if flat_m else 0
        tax_exempt = (tax_ex_m.group(1) == "YES") if tax_ex_m else True
        tax_pct = int(tax_ex_m.group(2)) if tax_ex_m else 0

        after_disc = max(0, subtotal - (subtotal * disc_pct) // 100 - flat_disc)
        if tax_exempt:
            net_total = after_disc
        else:
            net_total = after_disc + (after_disc * tax_pct) // 100

        def _flag(name: str) -> bool:
            m = re.search(rf"{name}=(true|false)", prompt)
            return bool(m and m.group(1) == "true")

        sla = _flag("sla_breach")
        sec = _flag("security_incident")
        vip = _flag("vip_account")
        intl = _flag("international")
        audit = _flag("manual_audit")
        refund = _flag("refund_requested")

        if sec or sla or net_total >= 50000:
            priority = "P0"
        elif vip or refund or net_total >= 15000:
            priority = "P1"
        else:
            priority = "P2"

        tags_set: set[str] = set()
        if sla:
            tags_set.add("sla-breach")
        if sec:
            tags_set.add("security")
        if vip:
            tags_set.add("vip")
        if intl:
            tags_set.add("international")
        if audit or net_total >= 30000:
            tags_set.add("audit")
        if refund:
            tags_set.add("refund")
        if has_void:
            tags_set.add("has-void")
        tags = sorted(tags_set)

        return {
            "summary_code": f"{category}-{active_cnt:02d}",
            "net_total_cents": net_total,
            "tax_exempt": tax_exempt,
            "priority": priority,
            "tags": tags,
            "checksum": (net_total % 97) + len(tags),
        }

    def generate(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ) -> str:
        del max_new_tokens
        user_content = ""
        sys_content = ""
        for msg in messages:
            role = msg.get("role")
            if role == "user":
                user_content = msg.get("content", "")
            elif role == "system":
                sys_content = msg.get("content", "")

        if temperature > 0.0:
            self._sample_nonce += 1
            sys_hash = sum(ord(ch) for ch in sys_content[-120:])
            slot = (self._sample_nonce + sys_hash) % 4
            prob_pass = self._deterministic_pass_prob(user_content, temperature=temperature)
            threshold = 0.28 + (slot / 3.0) * 0.44
            correct = prob_pass >= threshold
        else:
            prob_pass = self._deterministic_pass_prob(user_content, temperature=0.0)
            correct = prob_pass >= 0.48
        return self._synthesize_completion(user_content, correct=correct)

    def train_generation(
        self,
        task: TaskSpec,
        problems: list[Problem],
        generation: int,
        output_adapter_dir: Path,
        *,
        precollected_rollouts: list[RolloutRecord] | None = None,
        sft_examples: list[Any] | None = None,
        rollback_streak: int = 0,
        system_prompt_override: str | None = None,
    ) -> tuple[list[RolloutRecord], dict[str, float]]:
        del generation, system_prompt_override
        self._task_hint = task

        effective_lr, effective_kl_beta, lr_scale, kl_scale = compute_rollback_schedule(
            self.config, rollback_streak
        )
        self.last_effective_lr = effective_lr
        self.last_effective_kl_beta = effective_kl_beta

        sft_used = 0
        if self.config.enable_sft_bridge and sft_examples:
            sft_used = self.train_sft_bridge(
                task,
                sft_examples,
                learning_rate=effective_lr * 0.8,
            )
        else:
            self.last_sft_examples = 0

        tracker = RolloutTracker()
        if precollected_rollouts is not None:
            for rec in precollected_rollouts:
                tracker.add(rec)
        else:
            k = max(2, int(self.config.num_generations))
            for prob in problems:
                for g_idx in range(k):
                    prob_pass = self._deterministic_pass_prob(
                        f"{prob.id}:{prob.prompt}", temperature=0.8
                    )
                    # Mix successes & failures proportionally across K rollouts
                    threshold = 0.25 + (g_idx / max(1, k - 1)) * 0.5
                    correct = prob_pass >= threshold
                    comp = self._synthesize_completion(
                        prob.prompt, correct=correct, metadata=prob.metadata
                    )
                    res = task.verify(prob.prompt, comp, prob.metadata)
                    tracker.add(
                        RolloutRecord(
                            problem_id=prob.id,
                            genome_id=prob.genome_id,
                            score=res.score,
                            passed=res.passed,
                            reason=res.reason,
                            prompt=prob.prompt,
                            completion=comp,
                        )
                    )

        if self._step_cursor < len(self._step_deltas):
            delta = self._step_deltas[self._step_cursor]
        else:
            delta = 0.20 * lr_scale
        self._step_cursor += 1
        self.skill = max(0.0, min(1.0, self.skill + delta))

        self.save_adapter(output_adapter_dir)
        _, _, v2_stats = filter_informative_rollouts(problems, tracker.records)
        summary = tracker.summary()
        summary.update(
            {
                "sft_bridge_examples": float(sft_used),
                "informative_problems": float(v2_stats["informative_problems"]),
                "zero_var_filtered": float(v2_stats["zero_var_filtered"]),
                "all_passed": float(v2_stats["all_passed"]),
                "all_failed": float(v2_stats["all_failed"]),
                "effective_lr": float(effective_lr),
                "effective_kl_beta": float(effective_kl_beta),
                "lr_scale": round(float(lr_scale), 6),
                "kl_scale": round(float(kl_scale), 6),
            }
        )
        result_records = (
            list(precollected_rollouts)
            if precollected_rollouts is not None
            else tracker.records
        )
        return result_records, summary
