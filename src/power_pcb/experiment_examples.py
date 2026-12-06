"""Two verified practice problems and four disjoint teacher comparison problems."""

import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Lock

from evolft.types import Problem
from power_pcb.benchmarks import format_spec_prompt, get_seed_specs
from power_pcb.experiment_budget import BudgetedTeacher
from power_pcb.experiment_trace import write_json
from power_pcb.task import PowerPcbTask

PRACTICE_LAYOUT = {
    "Cin": (5.0, 7.0),
    "Q_hs": (10.5, 6.0),
    "Q_ls": (10.5, 11.5),
    "L1": (18.5, 9.0),
    "Cout": (23.5, 13.0),
}


def verified_examples(task: PowerPcbTask) -> list[tuple[str, str]]:
    examples = []
    for seed, frequency, capacitance in zip(get_seed_specs()[:2], (400, 800), (220, 470), strict=True):
        spec = replace(
            seed,
            spec_id=seed.spec_id.replace("seed_", "sft_"),
            name=f"Practice {seed.vin_v:g} V to {seed.vout_target_v:g} V buck",
            max_transient_mv=220.0,
            v_ds_max_v=32.0,
            max_ripple_mv=45.0,
            description="Training layout exercise with a 32 V switch rating.",
        )
        design = {
            "topology": "sync_buck",
            "f_sw_khz": frequency,
            "board_w_mm": 29,
            "board_h_mm": 20,
            "inductor_uh": 2.2,
            "c_in_uf": 22,
            "c_out_uf": capacitance,
            "c_out_type": "polymer",
            "trace_width_mm": 2.4,
            "snubber_enabled": False,
            "snubber_r_ohm": 8,
            "snubber_c_nf": 3.3,
            "duty_trim": 0,
            "mosfet_rds_mohm": 6,
            "placements": {
                name: {"x_mm": x, "y_mm": y, "rot_deg": 0, "side": "top"} for name, (x, y) in PRACTICE_LAYOUT.items()
            },
            "rationale": "Use a short input loop and a low-ESR output capacitor.",
        }
        prompt = format_spec_prompt(spec)
        completion = "```json\n" + json.dumps(design, separators=(",", ":")) + "\n```"
        result = task.verify(prompt, completion, {"power_spec": spec.to_dict()})
        if not (
            result.passed and result.details["geometry"]["drc_passed"] and result.details["sim"]["backend"] == "ngspice"
        ):
            raise RuntimeError(f"Practice answer {spec.spec_id} failed verification: {result.reason}")
        examples.append((prompt, completion))
    return examples


def teacher_probes(task: PowerPcbTask) -> list[Problem]:
    return task.get_seeds()[3:7]


def paired_probes(
    teacher: BudgetedTeacher,
    examples: list[tuple[str, str]],
    output: Path,
    checkpoint: Callable[[], None] | None = None,
) -> None:
    task = PowerPcbTask(backend="ngspice", snapshot_dir="")
    problems = teacher_probes(task)
    pairs = [
        {
            "problem_id": problem.id,
            "prompt": problem.prompt,
            "with_examples": {"status": "not_started", "passed": None},
            "without_examples": {"status": "not_started", "passed": None},
        }
        for problem in problems
    ]
    lock = Lock()

    def save(index, label, record):
        with lock:
            pairs[index][label] = record
            write_json(output, {"pairs": pairs})
            if checkpoint is not None:
                checkpoint()

    def probe(index: int, problem: Problem) -> None:
        def verify(completion: str):
            return task.verify(problem.prompt, completion, problem.metadata)

        orders = (("without_examples", []), ("with_examples", examples))
        if index % 2:
            orders = orders[::-1]
        for label, shown in orders:
            started = time.time()
            save(index, label, {"status": "started", "passed": None, "started_at_unix": started})
            answer, result = teacher.answer(task, problem, shown, verify, retries=0)
            returned = bool(answer) or result.reason == "empty_teacher_completion"
            save(
                index,
                label,
                {
                    "status": "scored" if returned else "no_answer",
                    "passed": result.passed if returned else None,
                    "reason": result.reason,
                    "completion": answer if returned else None,
                    "score": result.score if returned else None,
                    "started_at_unix": started,
                    "finished_at_unix": time.time(),
                },
            )

    write_json(output, {"pairs": pairs})
    with ThreadPoolExecutor(max_workers=4) as executor:
        pending = [executor.submit(probe, index, problem) for index, problem in enumerate(problems)]
        for future in pending:
            future.result()
