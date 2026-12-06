"""Tests for power_pcb: evolft TaskSpec integration, PCB DRC, physics, anti-hack, and rendering."""

from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from evolft import colab_runner
from evolft.registry import load_task_spec
from evolft.storage import RunStorage
from evolft.trainer import MockTrainer
from evolft.types import RunConfig, TaskSpec
from power_pcb.benchmarks import (
    format_spec_prompt,
    get_audit_specs,
    get_holdout_specs,
    get_seed_specs,
    resolve_spec,
)
from power_pcb.compare import MethodPoint, MethodSeries, write_comparison_report
from power_pcb.geometry import analyze_pcb_geometry
from power_pcb.schema import parse_design_json
from power_pcb.scoring import evaluate_design
from power_pcb.simulator import build_ngspice_netlist, simulate_power_circuit
from power_pcb.task import PowerPcbTask


def _good_design_dict(
    *,
    wide_hot_loop: bool = False,
    snubber_enabled: bool = True,
    f_sw_khz: float = 500.0,
    inductor_uh: float = 4.7,
    c_out_uf: float = 150.0,
    topology: str = "sync_buck",
    overlap: bool = False,
) -> dict:
    if wide_hot_loop:
        placements = {
            "Cin": {"x_mm": 4.0, "y_mm": 4.0, "rot_deg": 0, "side": "top"},
            "Q_hs": {"x_mm": 24.0, "y_mm": 4.0, "rot_deg": 0, "side": "top"},
            "Q_ls": {"x_mm": 24.0, "y_mm": 18.0, "rot_deg": 0, "side": "top"},
            "L1": {"x_mm": 14.0, "y_mm": 11.0, "rot_deg": 0, "side": "top"},
            "Cout": {"x_mm": 5.0, "y_mm": 17.0, "rot_deg": 0, "side": "top"},
        }
    elif overlap:
        placements = {
            "Cin": {"x_mm": 10.0, "y_mm": 10.0, "rot_deg": 0, "side": "top"},
            "Q_hs": {"x_mm": 10.5, "y_mm": 10.0, "rot_deg": 0, "side": "top"},
            "Q_ls": {"x_mm": 16.0, "y_mm": 10.0, "rot_deg": 0, "side": "top"},
            "L1": {"x_mm": 22.0, "y_mm": 10.0, "rot_deg": 0, "side": "top"},
            "Cout": {"x_mm": 22.0, "y_mm": 16.0, "rot_deg": 0, "side": "top"},
        }
    else:
        placements = {
            "Cin": {"x_mm": 5.0, "y_mm": 7.0, "rot_deg": 0, "side": "top"},
            "Q_hs": {"x_mm": 10.5, "y_mm": 6.0, "rot_deg": 0, "side": "top"},
            "Q_ls": {"x_mm": 10.5, "y_mm": 11.5, "rot_deg": 0, "side": "top"},
            "L1": {"x_mm": 18.5, "y_mm": 9.0, "rot_deg": 0, "side": "top"},
            "Cout": {"x_mm": 25.0, "y_mm": 14.0, "rot_deg": 0, "side": "top"},
            "Rsnub": {"x_mm": 10.5, "y_mm": 16.5, "rot_deg": 0, "side": "top"},
            "Csnub": {"x_mm": 14.0, "y_mm": 16.5, "rot_deg": 0, "side": "top"},
        }

    return {
        "topology": topology,
        "f_sw_khz": f_sw_khz,
        "board_w_mm": 29.0,
        "board_h_mm": 20.0,
        "inductor_uh": inductor_uh,
        "c_in_uf": 22.0,
        "c_out_uf": c_out_uf,
        "c_out_type": "mlcc",
        "trace_width_mm": 2.4,
        "snubber_enabled": snubber_enabled,
        "snubber_r_ohm": 8.0,
        "snubber_c_nf": 3.3,
        "duty_trim": 0.008,
        "mosfet_rds_mohm": 6.0,
        "placements": placements,
        "rationale": "Compact hot loop with tuned RC snubber.",
    }


def test_evolft_taskspec_protocol_and_loader(tmp_path: Path) -> None:
    task = PowerPcbTask(snapshot_dir=tmp_path / "snaps", snapshot_every_n=1, backend="ode")
    assert isinstance(task, TaskSpec)
    assert len(task.get_seeds()) == 9
    assert len(task.get_holdout()) == 6
    assert len(task.get_audit()) == 4

    # Also verify evolft's dynamic loader accepts file.py:Class syntax
    loaded = load_task_spec("src/power_pcb/task.py:PowerPcbTask")
    assert isinstance(loaded, TaskSpec)
    assert loaded.name == "power_pcb"


def test_parse_and_drc_overlap_detection() -> None:
    spec = get_seed_specs()[0]
    bad_json = "```json\n" + json.dumps(_good_design_dict(overlap=True)) + "\n```"
    out = evaluate_design(spec, bad_json, backend="ode", skip_sim_on_drc_fail=True)
    assert not out.passed
    assert out.stage_reached == "geometry_drc"
    assert out.reason == "drc_component_overlap"
    assert 0.0 < out.score < 0.25


def test_hot_loop_geometry_couples_to_ringing_and_snubber() -> None:
    spec = get_seed_specs()[3]  # L2 high parasitic 24V->5V
    tight_str = json.dumps(_good_design_dict(wide_hot_loop=False, snubber_enabled=True))
    wide_str = json.dumps(_good_design_dict(wide_hot_loop=True, snubber_enabled=False))

    out_tight = evaluate_design(spec, tight_str, backend="ode", skip_sim_on_drc_fail=False)
    out_wide = evaluate_design(spec, wide_str, backend="ode", skip_sim_on_drc_fail=False)

    assert out_tight.geometry is not None and out_wide.geometry is not None
    assert out_tight.sim is not None and out_wide.sim is not None
    assert out_tight.geometry.l_par_sw_nh < out_wide.geometry.l_par_sw_nh
    assert out_tight.sim.v_sw_peak_v < out_wide.sim.v_sw_peak_v
    assert out_tight.score > out_wide.score


def test_anti_hack_high_fsw_reduces_efficiency() -> None:
    spec = get_seed_specs()[0]
    normal = evaluate_design(spec, json.dumps(_good_design_dict(f_sw_khz=400.0)), backend="ode")
    crazy_fsw = evaluate_design(spec, json.dumps(_good_design_dict(f_sw_khz=2800.0)), backend="ode")

    assert normal.sim is not None and crazy_fsw.sim is not None
    assert crazy_fsw.sim.losses.switching_w > normal.sim.losses.switching_w
    assert crazy_fsw.sim.efficiency < normal.sim.efficiency


def test_ngspice_netlist_generation(tmp_path: Path) -> None:
    spec = get_seed_specs()[0]
    design, err = parse_design_json(json.dumps(_good_design_dict(topology="interleaved_2phase_buck")))
    assert err == "" and design is not None
    geom = analyze_pcb_geometry(spec, design)
    netlist, meta = build_ngspice_netlist(spec, design, geom, tmp_path / "wave.dat")
    assert "L_PAR_SW1" in netlist
    assert "L_PAR_SW2" in netlist
    assert "R_SNUB1" in netlist
    assert "V_ISENSE vout vout_load 0" in netlist.splitlines()
    assert f"wrdata {tmp_path / 'wave.dat'} v(vout) v(sw1) i(V_ISENSE)" in netlist.splitlines()
    assert "i(I_LOAD)" not in netlist
    (load_line,) = [line for line in netlist.splitlines() if line.startswith("I_LOAD ")]
    assert load_line.startswith("I_LOAD vout_load 0 PULSE(")
    low, high, *_ = load_line.removeprefix("I_LOAD vout_load 0 PULSE(").split()
    assert (float(low), float(high)) == (spec.i_step_low_a, spec.i_step_high_a)
    assert meta["n_phases"] == 2.0


def test_ode_waveform_uses_declared_step_currents() -> None:
    spec = get_seed_specs()[0]
    design, err = parse_design_json(json.dumps(_good_design_dict()))
    assert err == "" and design is not None
    geom = analyze_pcb_geometry(spec, design)

    sim = simulate_power_circuit(spec, design, geom, backend="ode")

    assert sim.converged
    assert sim.waveform_iload_a[0] == spec.i_step_low_a
    assert any(spec.i_step_low_a < current < spec.i_step_high_a for current in sim.waveform_iload_a)
    assert sim.waveform_iload_a[-1] == spec.i_step_high_a


def test_ga_mutated_prompt_spec_resolution() -> None:
    spec = get_seed_specs()[0]
    prompt = (
        format_spec_prompt(spec)
        .replace("Vin: 12.0 V", "Vin: 24.0 V")
        .replace("Max Output Ripple: 35.0 mVpp", "Max Output Ripple: 15.0 mVpp")
    )
    resolved = resolve_spec(prompt, {"power_spec": spec.to_dict()})
    assert resolved.vin_v == 24.0
    assert resolved.max_ripple_mv == 15.0


@pytest.mark.parametrize("board_limit", ["28.5x26", "34x19.5"])
def test_mutated_prompt_constraints_reach_geometry(board_limit: str) -> None:
    spec = get_seed_specs()[0]
    prompt = (
        format_spec_prompt(spec)
        .replace("Step load: 1.0 A -> 4.0 A", "Step load: 0.5 A -> 3.2 A")
        .replace("max 34x26 mm", f"max {board_limit} mm")
        .replace("Min Component Clearance: 0.6 mm", "Min Component Clearance: 0.9 mm")
        .replace("Copper: 2.0 oz", "Copper: 1.5 oz")
        .replace("Base Parasitic: 2.0 nH", "Base Parasitic: 4.2 nH")
    )
    resolved = resolve_spec(prompt, {"power_spec": spec.to_dict()})
    width, height = map(float, board_limit.split("x"))
    assert (resolved.board_max_w_mm, resolved.board_max_h_mm) == (width, height)
    assert (resolved.i_step_low_a, resolved.i_step_high_a) == (0.5, 3.2)
    assert resolved.min_clearance_mm == 0.9
    assert resolved.copper_oz == 1.5
    assert resolved.base_parasitic_nh == 4.2

    completion = json.dumps(_good_design_dict())
    original = evaluate_design(spec, completion, backend="ode")
    assert original.geometry is not None and original.geometry.drc_passed
    updated = evaluate_design(resolved, completion, backend="ode", skip_sim_on_drc_fail=True)
    assert not updated.passed
    assert updated.stage_reached == "geometry_drc"
    assert updated.reason == "drc_board_oversize"


def test_pcb_svg_kicad_export_and_snapshot_gallery(tmp_path: Path) -> None:
    completion = json.dumps(_good_design_dict())
    task = PowerPcbTask(snapshot_dir=tmp_path / "snaps", snapshot_every_n=1, backend="ode")
    prob = task.get_seeds()[0]

    res = task.verify(prob.prompt, completion, prob.metadata)
    assert res.score > 0.5
    assert "pcb_snapshot_svg" in res.details

    svg_path = Path(res.details["pcb_snapshot_svg"])
    assert svg_path.exists()
    svg_text = svg_path.read_text(encoding="utf-8")
    assert "<svg" in svg_text and "Vout Waveform" in svg_text and "Power Loss Breakdown" in svg_text

    kicad_path = svg_path.with_suffix(".kicad_pcb")
    assert kicad_path.exists()
    kicad_text = kicad_path.read_text(encoding="utf-8")
    assert "(kicad_pcb" in kicad_text and "(footprint" in kicad_text and "(segment" in kicad_text
    assert (tmp_path / "snaps" / "index.html").exists()


def test_comparison_report_generation(tmp_path: Path) -> None:
    s1 = MethodSeries(
        "Frontier One-Shot", "#94a3b8", [MethodPoint("Gen 0", 0, 0.58, 0.33), MethodPoint("Gen 3", 3, 0.58, 0.33)]
    )
    s2 = MethodSeries(
        "Fixed + Search", "#f59e0b", [MethodPoint("Gen 0", 0, 0.45, 0.17), MethodPoint("Gen 3", 3, 0.62, 0.50)]
    )
    s3 = MethodSeries(
        "Continual FT Swarm", "#10b981", [MethodPoint("Gen 0", 0, 0.45, 0.17), MethodPoint("Gen 3", 3, 0.84, 0.83)]
    )
    report = write_comparison_report(tmp_path / "report", [s1, s2, s3], [s1, s2, s3])
    assert report.exists()
    assert (tmp_path / "report" / "chart_budget_comparison.svg").exists()
    assert (tmp_path / "report" / "chart_audit_transfer.svg").exists()


def test_comparison_cli_mock_run(tmp_path: Path) -> None:
    storage = RunStorage(tmp_path / "downloaded")
    remote_run_dir = "/content/evolft/runs/pcb"
    config = RunConfig(task="power_pcb.task:PowerPcbTask", trainer="mock", run_dir=remote_run_dir)
    storage.save_config(config)
    storage.save_state(
        {
            "champion_gen": 1,
            "current_generation": 2,
            "champion_adapter_path": f"{remote_run_dir}/adapters/gen_0001",
        }
    )
    MockTrainer(config, initial_skill=0.85).save_adapter(storage.adapters_dir / "gen_0001")

    script = Path(__file__).resolve().parents[1] / "scripts" / "power_pcb_compare.py"
    result = subprocess.run(
        [sys.executable, str(script), "--run-dir", str(storage.run_dir), "--trainer", "mock"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    out_dir = storage.run_dir / "comparison"
    report = (out_dir / "comparison_report.html").read_text(encoding="utf-8")
    assert "Holdout Policy Comparison" in report
    assert "Gen 0 baseline" in report and "Champion (Gen 1)" in report
    assert "Holdout score" in result.stdout and "Audit OOD score" in result.stdout
    metrics = json.loads((out_dir / "comparison_data.json").read_text(encoding="utf-8"))
    for key, specs in (("budget_comparison", get_holdout_specs()), ("audit_transfer", get_audit_specs())):
        assert len(metrics[key]) == 2
        for policy in metrics[key]:
            (point,) = policy["points"]
            assert point["per_spec_scores"].keys() == {spec.spec_id for spec in specs}
            assert "mean_score" in point and "pass_rate" in point


@pytest.mark.parametrize("override", [None, "/content/custom snapshots", ""])
def test_colab_remote_snapshot_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    override: str | None,
) -> None:
    if override is None:
        monkeypatch.delenv("POWER_PCB_SNAPSHOT_DIR", raising=False)
    else:
        monkeypatch.setenv("POWER_PCB_SNAPSHOT_DIR", override)
    monkeypatch.setattr(colab_runner.shutil, "which", lambda _: "/fake/colab")
    monkeypatch.setattr(colab_runner, "_package_workspace", lambda *_: None)
    commands: list[list[str]] = []
    remote_config: dict = {}

    def fake_colab(args: list[str], **kwargs: bool) -> subprocess.CompletedProcess[str]:
        commands.append(args)
        if args[0] == "upload" and args[-1].endswith("run_config.json"):
            remote_config.update(json.loads(Path(args[-2]).read_text(encoding="utf-8")))
        if args[0] == "download":
            with tarfile.open(args[-1], "w:gz"):
                pass
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(colab_runner, "_run_colab_cmd", fake_colab)
    colab_runner.run_on_colab(RunConfig(run_dir=str(tmp_path / "pcb run")))

    (entrypoint,) = [args for args in commands if args[-1].endswith("colab_entrypoint.py")]
    remote_env = [value for flag, value in zip(entrypoint, entrypoint[1:]) if flag == "--env"]
    assert remote_config["run_dir"] == "/content/evolft/runs/pcb run"
    expected = override if override is not None else f"{remote_config['run_dir']}/pcb_snapshots"
    assert f"POWER_PCB_SNAPSHOT_DIR={expected}" in remote_env


def test_colab_can_require_requested_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(colab_runner.shutil, "which", lambda _: "/fake/colab")
    monkeypatch.setattr(colab_runner, "_package_workspace", lambda *_: None)
    commands = []

    def unavailable(args, **kwargs):
        commands.append(args)
        return subprocess.CompletedProcess(args, 1, stderr="out of capacity")

    monkeypatch.setattr(colab_runner, "_run_colab_cmd", unavailable)
    with pytest.raises(RuntimeError, match="out of capacity"):
        colab_runner.run_on_colab(
            RunConfig(run_dir=str(tmp_path)),
            gpu="A100",
            session_name="trial",
            allow_gpu_fallback=False,
        )
    assert commands == [["new", "-s", "trial", "--gpu", "A100"]]


def test_retry_feedback_reports_submitted_board_size_and_required_shifts() -> None:
    task = PowerPcbTask(backend="ode", snapshot_dir="")
    problem = task.get_seeds()[0]
    design = _good_design_dict()
    design["board_w_mm"] = 110
    feedback = task.verify(problem.prompt, json.dumps(design), problem.metadata).details["retry_feedback"]
    assert feedback["board_dimensions"]["board_w_mm"] == {
        "actual_mm": 110.0,
        "min_mm": 8.0,
        "max_mm": 34.0,
    }

    design["board_w_mm"] = 29
    design["placements"]["Cin"].update(x_mm=0, y_mm=22)
    feedback = task.verify(problem.prompt, json.dumps(design), problem.metadata).details["retry_feedback"]
    [outside] = feedback["outside_board"]
    assert outside["component"] == "Cin"
    assert outside["dx_mm"] > 0 and outside["dy_mm"] < 0
