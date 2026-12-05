"""TaskSpec: Strict Ops/Order Triage & Ledger JSON Extraction."""

from __future__ import annotations

from dataclasses import dataclass
import json
import random
import re
from typing import Any

from evolft.types import Problem, VerifyResult

REQUIRED_KEYS = frozenset(
    {
        "summary_code",
        "net_total_cents",
        "tax_exempt",
        "priority",
        "tags",
        "checksum",
    }
)

CATEGORIES = ("OPS", "FIN", "SEC", "LOG")

_SYSTEM_PROMPT = (
    "You are a precision ledger and operations triage extractor. "
    "Follow every calculation and formatting rule strictly.\n"
    "Output MUST contain ONLY two XML sections in exact order:\n"
    "<reasoning>brief step-by-step calculation</reasoning>\n"
    "<json>{...}</json>\n"
    "Do NOT wrap the JSON in markdown code fences (no ```json) and do NOT add any text after </json>.\n"
    "The JSON object MUST have exactly these 6 keys:\n"
    '- "summary_code": "<CATEGORY>-<2-digit active item count>" (e.g. "OPS-03")\n'
    '- "net_total_cents": integer cents after discounts and applicable tax\n'
    '- "tax_exempt": boolean\n'
    '- "priority": "P0", "P1", or "P2"\n'
    '- "tags": sorted, unique, lowercase list of applicable tag strings\n'
    '- "checksum": integer equal to (net_total_cents % 97) + len(tags)'
)


@dataclass(frozen=True)
class _LineItem:
    name: str
    qty: int
    unit_cents: int
    cancelled: bool = False


def _compute_expected(
    *,
    category: str,
    items: list[_LineItem],
    discount_pct: int,
    flat_discount_cents: int,
    tax_exempt: bool,
    tax_pct: int,
    sla_breach: bool,
    security_incident: bool,
    vip_account: bool,
    international: bool,
    needs_audit: bool,
    refund_requested: bool,
) -> dict[str, Any]:
    active_items = [it for it in items if not it.cancelled]
    active_count = len(active_items)
    subtotal_cents = sum(it.qty * it.unit_cents for it in active_items)

    pct_off = (subtotal_cents * discount_pct) // 100
    after_discount = max(0, subtotal_cents - pct_off - flat_discount_cents)

    if tax_exempt or tax_pct == 0:
        net_total_cents = after_discount
    else:
        tax_cents = (after_discount * tax_pct) // 100
        net_total_cents = after_discount + tax_cents

    if security_incident or sla_breach or net_total_cents >= 50000:
        priority = "P0"
    elif vip_account or refund_requested or net_total_cents >= 15000:
        priority = "P1"
    else:
        priority = "P2"

    tags_set: set[str] = set()
    if sla_breach:
        tags_set.add("sla-breach")
    if security_incident:
        tags_set.add("security")
    if vip_account:
        tags_set.add("vip")
    if international:
        tags_set.add("international")
    if needs_audit or net_total_cents >= 30000:
        tags_set.add("audit")
    if refund_requested:
        tags_set.add("refund")
    if any(it.cancelled for it in items):
        tags_set.add("has-void")
    tags = sorted(tags_set)

    summary_code = f"{category}-{active_count:02d}"
    checksum = (net_total_cents % 97) + len(tags)

    return {
        "summary_code": summary_code,
        "net_total_cents": net_total_cents,
        "tax_exempt": tax_exempt,
        "priority": priority,
        "tags": tags,
        "checksum": checksum,
    }


def _render_ticket_prompt(
    *,
    ticket_id: str,
    category: str,
    items: list[_LineItem],
    discount_pct: int,
    flat_discount_cents: int,
    tax_exempt: bool,
    tax_pct: int,
    sla_breach: bool,
    security_incident: bool,
    vip_account: bool,
    international: bool,
    needs_audit: bool,
    refund_requested: bool,
    extra_noise: str = "",
) -> str:
    lines = [
        f"Ticket ID: {ticket_id}",
        f"Department Category: {category}",
        "Line Items:",
    ]
    for idx, it in enumerate(items, start=1):
        status = "CANCELLED (ignore for count & total)" if it.cancelled else "ACTIVE"
        lines.append(
            f"  {idx}. {it.name} | qty={it.qty} | unit_price={it.unit_cents} cents | status={status}"
        )

    lines.extend(
        [
            "",
            "Billing & Classification Rules:",
            f"- Percentage discount on active subtotal: {discount_pct}% (floor integer division: subtotal * {discount_pct} // 100).",
            f"- Flat coupon discount after percentage discount: {flat_discount_cents} cents (floor total at 0).",
            f"- Tax exempt: {'YES' if tax_exempt else 'NO'} (if NO, apply {tax_pct}% tax via floor(discounted_cents * {tax_pct} // 100)).",
            f"- Flags: sla_breach={'true' if sla_breach else 'false'}, "
            f"security_incident={'true' if security_incident else 'false'}, "
            f"vip_account={'true' if vip_account else 'false'}, "
            f"international={'true' if international else 'false'}, "
            f"manual_audit={'true' if needs_audit else 'false'}, "
            f"refund_requested={'true' if refund_requested else 'false'}.",
            "- Priority rules: P0 if security_incident OR sla_breach OR net_total_cents >= 50000; "
            "else P1 if vip_account OR refund_requested OR net_total_cents >= 15000; else P2.",
            "- Tag rules (lowercase, unique, sorted): include 'sla-breach' if sla_breach; "
            "'security' if security_incident; 'vip' if vip_account; 'international' if international; "
            "'audit' if manual_audit or net_total_cents >= 30000; 'refund' if refund_requested; "
            "'has-void' if at least one line item has status=CANCELLED.",
            "- summary_code = '<Department Category>-<2-digit count of ACTIVE items>'.",
            "- checksum = (net_total_cents % 97) + len(tags).",
        ]
    )
    if extra_noise:
        lines.append(f"- Note from caller (ignore speculative estimates): {extra_noise}")
    return "\n".join(lines)


def _build_scenario(
    *,
    problem_id: str,
    category: str,
    items: list[_LineItem],
    discount_pct: int = 0,
    flat_discount_cents: int = 0,
    tax_exempt: bool = False,
    tax_pct: int = 10,
    sla_breach: bool = False,
    security_incident: bool = False,
    vip_account: bool = False,
    international: bool = False,
    needs_audit: bool = False,
    refund_requested: bool = False,
    extra_noise: str = "",
    source_seed_id: str | None = None,
    genome_id: str | None = None,
    is_replay: bool = False,
) -> Problem:
    expected = _compute_expected(
        category=category,
        items=items,
        discount_pct=discount_pct,
        flat_discount_cents=flat_discount_cents,
        tax_exempt=tax_exempt,
        tax_pct=tax_pct,
        sla_breach=sla_breach,
        security_incident=security_incident,
        vip_account=vip_account,
        international=international,
        needs_audit=needs_audit,
        refund_requested=refund_requested,
    )
    prompt = _render_ticket_prompt(
        ticket_id=problem_id.upper(),
        category=category,
        items=items,
        discount_pct=discount_pct,
        flat_discount_cents=flat_discount_cents,
        tax_exempt=tax_exempt,
        tax_pct=tax_pct,
        sla_breach=sla_breach,
        security_incident=security_incident,
        vip_account=vip_account,
        international=international,
        needs_audit=needs_audit,
        refund_requested=refund_requested,
        extra_noise=extra_noise,
    )
    spec = {
        "category": category,
        "items": [
            {
                "name": it.name,
                "qty": it.qty,
                "unit_cents": it.unit_cents,
                "cancelled": it.cancelled,
            }
            for it in items
        ],
        "discount_pct": discount_pct,
        "flat_discount_cents": flat_discount_cents,
        "tax_exempt": tax_exempt,
        "tax_pct": tax_pct,
        "sla_breach": sla_breach,
        "security_incident": security_incident,
        "vip_account": vip_account,
        "international": international,
        "needs_audit": needs_audit,
        "refund_requested": refund_requested,
    }
    return Problem(
        id=problem_id,
        prompt=prompt,
        metadata={"expected": expected, "spec": spec},
        source_seed_id=source_seed_id,
        genome_id=genome_id,
        is_replay=is_replay,
    )


def _strip_optional_qwen_think(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("<think>") and "<reasoning>" in stripped:
        idx = stripped.find("</think>")
        if idx != -1:
            return stripped[idx + len("</think>") :].strip()
    return stripped


def _extract_contract_parts(completion: str) -> tuple[bool, bool, str | None]:
    """Return (strict_format_ok, has_tags_relaxed, json_candidate_str)."""
    text = _strip_optional_qwen_think(completion)
    has_fence = "```" in text

    strict_match = re.fullmatch(
        r"<reasoning>(.*?)</reasoning>\s*<json>(.*?)</json>",
        text,
        flags=re.DOTALL,
    )
    if strict_match and not has_fence:
        return True, True, strict_match.group(2).strip()

    json_match = re.search(r"<json>(.*?)</json>", text, flags=re.DOTALL)
    if json_match:
        return False, True, json_match.group(1).strip()

    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        return False, False, brace_match.group(0).strip()

    return False, False, None


class JsonExtractTask:
    """Verifiable structured extraction + deterministic arithmetic & rule triage."""

    name = "json_extract"
    description = (
        "Ops/order triage extraction into strict <reasoning> + <json> contract "
        "with arithmetic, tax/discount rules, priority classification, and mod-97 checksum."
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
        del prompt  # verification uses exact ground truth stored in metadata
        expected: dict[str, Any] = metadata["expected"]

        strict_fmt, has_json_tags, json_raw = _extract_contract_parts(completion)
        score = 0.0
        failures: list[str] = []

        if strict_fmt:
            score += 0.20
        elif has_json_tags:
            score += 0.08
            failures.append("format_violation")
        else:
            failures.append("format_violation")

        if json_raw is None:
            return VerifyResult(passed=False, score=score, reason="json_parse_error")

        try:
            parsed = json.loads(json_raw)
        except json.JSONDecodeError:
            return VerifyResult(passed=False, score=score, reason="json_parse_error")

        if not isinstance(parsed, dict):
            return VerifyResult(passed=False, score=score, reason="json_not_object")

        keys = set(parsed.keys())
        if keys == REQUIRED_KEYS:
            score += 0.15
        else:
            missing = REQUIRED_KEYS - keys
            extra = keys - REQUIRED_KEYS
            overlap = len(REQUIRED_KEYS & keys) / len(REQUIRED_KEYS)
            score += 0.08 * overlap
            failures.append(
                f"schema_mismatch(missing={len(missing)},extra={len(extra)})"
            )

        if parsed.get("summary_code") == expected["summary_code"]:
            score += 0.15
        else:
            failures.append("summary_code_mismatch")

        exp_total = int(expected["net_total_cents"])
        got_total = parsed.get("net_total_cents")
        if isinstance(got_total, int) and not isinstance(got_total, bool):
            if got_total == exp_total:
                score += 0.20
            elif exp_total > 0 and abs(got_total - exp_total) <= max(1, exp_total // 100):
                score += 0.05
                failures.append("net_total_mismatch")
            else:
                failures.append("net_total_mismatch")
        else:
            failures.append("net_total_mismatch")

        if parsed.get("tax_exempt") is expected["tax_exempt"]:
            score += 0.05
        else:
            failures.append("tax_exempt_mismatch")

        if parsed.get("priority") == expected["priority"]:
            score += 0.05
        else:
            failures.append("priority_mismatch")

        exp_tags = list(expected["tags"])
        got_tags = parsed.get("tags")
        if isinstance(got_tags, list) and all(isinstance(t, str) for t in got_tags):
            if got_tags == exp_tags:
                score += 0.10
            else:
                exp_set, got_set = set(exp_tags), set(got_tags)
                union = exp_set | got_set
                jaccard = (len(exp_set & got_set) / len(union)) if union else 1.0
                score += 0.06 * jaccard
                failures.append("tags_mismatch")
        else:
            failures.append("tags_mismatch")

        got_checksum = parsed.get("checksum")
        if (
            isinstance(got_checksum, int)
            and not isinstance(got_checksum, bool)
            and got_checksum == expected["checksum"]
        ):
            score += 0.10
        else:
            failures.append("checksum_mismatch")

        score = round(min(1.0, max(0.0, score)), 4)
        passed = score >= 0.85
        reason = "passed" if passed else (failures[0] if failures else "partial_failure")
        return VerifyResult(
            passed=passed,
            score=score,
            reason=reason,
            details={"failures": failures},
        )

    def mutate_programmatically(
        self, seed: Problem, instruction: str, rng: random.Random, new_id: str
    ) -> Problem:
        base_spec = dict(seed.metadata.get("spec", {}))
        items = [
            _LineItem(
                name=str(it["name"]),
                qty=int(it["qty"]),
                unit_cents=int(it["unit_cents"]),
                cancelled=bool(it.get("cancelled", False)),
            )
            for it in base_spec.get("items", [])
        ]
        if not items:
            items = [_LineItem("Core License", 2, 4500, False)]

        category = str(base_spec.get("category", "OPS"))
        discount_pct = int(base_spec.get("discount_pct", 0))
        flat_discount_cents = int(base_spec.get("flat_discount_cents", 0))
        tax_exempt = bool(base_spec.get("tax_exempt", False))
        tax_pct = int(base_spec.get("tax_pct", 10))
        sla_breach = bool(base_spec.get("sla_breach", False))
        security_incident = bool(base_spec.get("security_incident", False))
        vip_account = bool(base_spec.get("vip_account", False))
        international = bool(base_spec.get("international", False))
        needs_audit = bool(base_spec.get("needs_audit", False))
        refund_requested = bool(base_spec.get("refund_requested", False))

        inst_lower = instruction.lower()
        noise = ""

        # Apply instruction-guided mutations deterministically
        if any(k in inst_lower for k in ("void", "cancel", "noise", "distractor")):
            items.append(
                _LineItem(
                    name="Duplicate Placeholder Fee",
                    qty=rng.randint(1, 3),
                    unit_cents=rng.choice([2500, 4800, 9900]),
                    cancelled=True,
                )
            )
            noise = f"Customer previously guessed total around {rng.randint(5000, 60000)} cents."

        if any(k in inst_lower for k in ("discount", "coupon", "arithmetic", "edge")):
            discount_pct = rng.choice([5, 7, 12, 15, 18])
            flat_discount_cents = rng.choice([150, 375, 520, 890])
            for idx, it in enumerate(items):
                if not it.cancelled and idx == 0:
                    items[idx] = _LineItem(
                        name=it.name,
                        qty=max(1, it.qty + rng.choice([1, 2])),
                        unit_cents=it.unit_cents + rng.choice([125, 250, 475]),
                        cancelled=False,
                    )

        if any(k in inst_lower for k in ("tax", "boundary", "threshold")):
            tax_exempt = not tax_exempt
            tax_pct = rng.choice([8, 10, 12])

        if any(k in inst_lower for k in ("tag", "priority", "compose", "multi")):
            if rng.random() < 0.5:
                vip_account = not vip_account
            if rng.random() < 0.5:
                international = not international
            if rng.random() < 0.4:
                sla_breach = not sla_breach
            category = rng.choice(CATEGORIES)

        # Always introduce at least mild variation so mutated batch differs from seed
        if len(items) < 5 and rng.random() < 0.7:
            items.append(
                _LineItem(
                    name=rng.choice(
                        [
                            "API Burst Pack",
                            "Compliance Add-on",
                            "Edge Gateway Seat",
                            "Priority Support Block",
                        ]
                    ),
                    qty=rng.randint(1, 4),
                    unit_cents=rng.choice([1250, 2750, 4100, 6400]),
                    cancelled=False,
                )
            )
        if discount_pct == int(base_spec.get("discount_pct", 0)):
            discount_pct = rng.choice([5, 10, 12, 15])

        return _build_scenario(
            problem_id=new_id,
            category=category,
            items=items,
            discount_pct=discount_pct,
            flat_discount_cents=flat_discount_cents,
            tax_exempt=tax_exempt,
            tax_pct=tax_pct,
            sla_breach=sla_breach,
            security_incident=security_incident,
            vip_account=vip_account,
            international=international,
            needs_audit=needs_audit,
            refund_requested=refund_requested,
            extra_noise=noise,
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

        # Structured scenario spec format preferred
        items_raw = data.get("items")
        category = str(data.get("category", "")).upper()
        if isinstance(items_raw, list) and category in CATEGORIES and items_raw:
            try:
                items = [
                    _LineItem(
                        name=str(it["name"]),
                        qty=int(it["qty"]),
                        unit_cents=int(it["unit_cents"]),
                        cancelled=bool(it.get("cancelled", False)),
                    )
                    for it in items_raw
                ]
                if not any(not it.cancelled for it in items):
                    return None
                return _build_scenario(
                    problem_id=new_id,
                    category=category,
                    items=items,
                    discount_pct=max(0, min(90, int(data.get("discount_pct", 0)))),
                    flat_discount_cents=max(0, int(data.get("flat_discount_cents", 0))),
                    tax_exempt=bool(data.get("tax_exempt", False)),
                    tax_pct=max(0, min(30, int(data.get("tax_pct", 10)))),
                    sla_breach=bool(data.get("sla_breach", False)),
                    security_incident=bool(data.get("security_incident", False)),
                    vip_account=bool(data.get("vip_account", False)),
                    international=bool(data.get("international", False)),
                    needs_audit=bool(data.get("needs_audit", False)),
                    refund_requested=bool(data.get("refund_requested", False)),
                    extra_noise=str(data.get("extra_noise", "")),
                    source_seed_id=seed.id,
                )
            except (KeyError, TypeError, ValueError):
                return None

        return None

    @staticmethod
    def _make_seeds() -> list[Problem]:
        return [
            _build_scenario(
                problem_id="seed_01",
                category="OPS",
                items=[
                    _LineItem("Compute Node Pack", 2, 4500),
                    _LineItem("Storage Add-on", 1, 1500),
                ],
                discount_pct=10,
                tax_exempt=False,
                tax_pct=10,
                vip_account=True,
            ),
            _build_scenario(
                problem_id="seed_02",
                category="FIN",
                items=[
                    _LineItem("Annual Seat License", 4, 3200),
                    _LineItem("Old Seat Adjustment", 2, 1000, cancelled=True),
                    _LineItem("Wire Processing", 1, 800),
                ],
                discount_pct=5,
                flat_discount_cents=200,
                tax_exempt=True,
                needs_audit=True,
            ),
            _build_scenario(
                problem_id="seed_03",
                category="SEC",
                items=[
                    _LineItem("Hardware Key Bundle", 3, 5500),
                    _LineItem("Incident Forensics", 2, 12000),
                ],
                discount_pct=0,
                tax_exempt=False,
                tax_pct=8,
                security_incident=True,
                international=True,
            ),
            _build_scenario(
                problem_id="seed_04",
                category="LOG",
                items=[
                    _LineItem("Freight Pallet", 5, 2100),
                    _LineItem("Cancelled Express Air", 1, 9000, cancelled=True),
                ],
                discount_pct=12,
                flat_discount_cents=300,
                tax_exempt=False,
                tax_pct=10,
                sla_breach=True,
                extra_noise="Ops note: preliminary invoice showed 15000 cents before cancellations.",
            ),
            _build_scenario(
                problem_id="seed_05",
                category="OPS",
                items=[
                    _LineItem("Telemetry Collector", 6, 1250),
                    _LineItem("Backup Snapshot", 2, 1800),
                    _LineItem("Voided Staging Pod", 3, 2200, cancelled=True),
                ],
                discount_pct=15,
                flat_discount_cents=250,
                tax_exempt=False,
                tax_pct=8,
                international=True,
                refund_requested=False,
            ),
            _build_scenario(
                problem_id="seed_06",
                category="FIN",
                items=[
                    _LineItem("Enterprise Ledger Module", 1, 28000),
                    _LineItem("Sandbox Credit", 2, 1500),
                ],
                discount_pct=10,
                flat_discount_cents=1000,
                tax_exempt=True,
                refund_requested=True,
                vip_account=True,
            ),
            _build_scenario(
                problem_id="seed_07",
                category="SEC",
                items=[
                    _LineItem("Zero-Trust Proxy", 4, 4200),
                    _LineItem("Legacy VPN Token", 2, 950, cancelled=True),
                    _LineItem("Penetration Retest", 1, 9500),
                ],
                discount_pct=8,
                tax_exempt=False,
                tax_pct=10,
                needs_audit=True,
            ),
            _build_scenario(
                problem_id="seed_08",
                category="LOG",
                items=[
                    _LineItem("Cold Chain Sensor", 8, 950),
                    _LineItem("Customs Brokerage", 1, 3400),
                ],
                discount_pct=5,
                flat_discount_cents=450,
                tax_exempt=True,
                international=True,
                sla_breach=False,
            ),
            _build_scenario(
                problem_id="seed_09",
                category="OPS",
                items=[
                    _LineItem("GPU Quota Block", 2, 22000),
                    _LineItem("Support Retainer", 1, 8500),
                    _LineItem("Duplicate Quota", 1, 22000, cancelled=True),
                ],
                discount_pct=10,
                flat_discount_cents=500,
                tax_exempt=False,
                tax_pct=10,
                vip_account=True,
                sla_breach=True,
            ),
            _build_scenario(
                problem_id="seed_10",
                category="FIN",
                items=[
                    _LineItem("Tax Filing API", 3, 2400),
                    _LineItem("Archive Storage", 2, 650),
                ],
                discount_pct=0,
                flat_discount_cents=150,
                tax_exempt=False,
                tax_pct=8,
            ),
            _build_scenario(
                problem_id="seed_11",
                category="SEC",
                items=[
                    _LineItem("SOC2 Readiness Pack", 1, 34000),
                    _LineItem("Cancelled Hardware Appliance", 2, 7500, cancelled=True),
                ],
                discount_pct=15,
                flat_discount_cents=400,
                tax_exempt=True,
                security_incident=False,
                needs_audit=True,
                international=True,
            ),
            _build_scenario(
                problem_id="seed_12",
                category="LOG",
                items=[
                    _LineItem("Warehouse Scanner", 3, 5100),
                    _LineItem("Battery Pack", 5, 720),
                    _LineItem("Voided Label Printer", 1, 4100, cancelled=True),
                ],
                discount_pct=7,
                flat_discount_cents=180,
                tax_exempt=False,
                tax_pct=10,
                refund_requested=True,
            ),
        ]

    @staticmethod
    def _make_holdout() -> list[Problem]:
        return [
            _build_scenario(
                problem_id="hold_01",
                category="OPS",
                items=[
                    _LineItem("Cluster Worker Node", 3, 6100),
                    _LineItem("Cancelled Worker Node", 2, 6100, cancelled=True),
                    _LineItem("Ingress Bandwidth", 2, 1450),
                ],
                discount_pct=12,
                flat_discount_cents=350,
                tax_exempt=False,
                tax_pct=10,
                vip_account=True,
                extra_noise="Draft estimate on Slack said $250 flat.",
            ),
            _build_scenario(
                problem_id="hold_02",
                category="FIN",
                items=[
                    _LineItem("Payroll Connector", 2, 7800),
                    _LineItem("FX Settlement", 4, 1325),
                ],
                discount_pct=7,
                flat_discount_cents=275,
                tax_exempt=True,
                international=True,
                needs_audit=True,
            ),
            _build_scenario(
                problem_id="hold_03",
                category="SEC",
                items=[
                    _LineItem("Emergency Key Rotation", 1, 18500),
                    _LineItem("SIEM Ingestion Tier", 3, 4400),
                    _LineItem("Test Sensor", 4, 900, cancelled=True),
                ],
                discount_pct=5,
                flat_discount_cents=500,
                tax_exempt=False,
                tax_pct=8,
                security_incident=True,
                sla_breach=True,
            ),
            _build_scenario(
                problem_id="hold_04",
                category="LOG",
                items=[
                    _LineItem("Priority Container", 2, 19500),
                    _LineItem("Port Handling", 1, 4800),
                ],
                discount_pct=15,
                flat_discount_cents=600,
                tax_exempt=False,
                tax_pct=10,
                international=True,
                refund_requested=True,
            ),
            _build_scenario(
                problem_id="hold_05",
                category="OPS",
                items=[
                    _LineItem("Edge Cache POP", 5, 1950),
                    _LineItem("Voided Origin Shield", 1, 4500, cancelled=True),
                ],
                discount_pct=8,
                flat_discount_cents=120,
                tax_exempt=True,
            ),
            _build_scenario(
                problem_id="hold_06",
                category="FIN",
                items=[
                    _LineItem("Treasury Forecast Seat", 3, 11200),
                    _LineItem("Reconciliation Job", 2, 3900),
                    _LineItem("Cancelled Training", 1, 7000, cancelled=True),
                ],
                discount_pct=10,
                flat_discount_cents=750,
                tax_exempt=False,
                tax_pct=12,
                vip_account=True,
                needs_audit=True,
            ),
            _build_scenario(
                problem_id="hold_07",
                category="SEC",
                items=[
                    _LineItem("WAF Enterprise Rulebook", 2, 6750),
                    _LineItem("DDoS Scrubbing Burst", 1, 14200),
                ],
                discount_pct=14,
                flat_discount_cents=410,
                tax_exempt=False,
                tax_pct=8,
                sla_breach=True,
                international=True,
            ),
            _build_scenario(
                problem_id="hold_08",
                category="LOG",
                items=[
                    _LineItem("RFID Gate Kit", 4, 3350),
                    _LineItem("Cancelled Forklift Mount", 2, 2900, cancelled=True),
                    _LineItem("Calibration Visit", 1, 2100),
                ],
                discount_pct=6,
                flat_discount_cents=240,
                tax_exempt=True,
                refund_requested=False,
            ),
            _build_scenario(
                problem_id="hold_09",
                category="OPS",
                items=[
                    _LineItem("Dedicated Inference Pod", 2, 26500),
                    _LineItem("Model Weight Snapshot", 3, 1200),
                ],
                discount_pct=11,
                flat_discount_cents=900,
                tax_exempt=False,
                tax_pct=10,
                vip_account=True,
            ),
            _build_scenario(
                problem_id="hold_10",
                category="FIN",
                items=[
                    _LineItem("Invoice OCR Pages", 7, 640),
                    _LineItem("GL Export Hook", 1, 2800),
                    _LineItem("Voided Legacy Bridge", 2, 3100, cancelled=True),
                ],
                discount_pct=9,
                flat_discount_cents=115,
                tax_exempt=False,
                tax_pct=8,
                refund_requested=True,
            ),
            _build_scenario(
                problem_id="hold_11",
                category="SEC",
                items=[
                    _LineItem("Vault KMS Partition", 3, 5200),
                    _LineItem("Audit Trail Stream", 2, 3150),
                ],
                discount_pct=12,
                flat_discount_cents=320,
                tax_exempt=True,
                security_incident=False,
                needs_audit=True,
                vip_account=True,
            ),
            _build_scenario(
                problem_id="hold_12",
                category="LOG",
                items=[
                    _LineItem("Automated Parcel Sorter", 1, 41500),
                    _LineItem("Spare Optical Head", 3, 2950),
                    _LineItem("Cancelled Conveyor Belt", 1, 18000, cancelled=True),
                ],
                discount_pct=15,
                flat_discount_cents=850,
                tax_exempt=False,
                tax_pct=10,
                sla_breach=True,
                international=True,
                extra_noise="Caller asked if tax applies—check exact rule above.",
            ),
        ]
