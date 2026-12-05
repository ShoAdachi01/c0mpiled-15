import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from power_pcb import one_shot_protocol as protocol
from power_pcb.benchmarks import get_seed_specs


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_strict_seal_rejects_unverified_cases_and_keeps_answers_private(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    public = tmp_path / "run"
    private = tmp_path / "private"
    visited = []
    training = [get_seed_specs()[0]]

    def verify(spec, answer, *, backend, strict):
        assert backend == "ngspice" and strict
        visited.append(spec)
        return SimpleNamespace(passed=len(visited) > 1, sim=SimpleNamespace(backend="ngspice"), score=0.88)

    monkeypatch.setattr(protocol, "evaluate_design", verify)
    protocol.freeze(public, repo, witness_dir=private, prove=lambda spec: "private-answer-" + spec.spec_id,
                    training_specs=training, seed=7171)
    manifest = json.loads((public / "manifest.json").read_text())
    final = [protocol.PowerSpec.from_dict(row) for row in json.loads((public / "sealed-final-specs.json").read_text())]
    assert len(final) == 12 and len(visited) == 13 and visited[0] not in final
    assert len(json.loads((public / "development-specs.json").read_text())) == 22
    assert all(not protocol.near_training_spec(case, known) for case in final for known in training + protocol.development_specs())
    assert manifest["final_shards"] == [[spec.spec_id for spec in protocol.shard_specs(final, i)] for i in range(3)]
    assert len({case for shard in manifest["final_shards"] for case in shard}) == 12
    assert manifest["feasibility"] == {"verified": 12, "witness_sha256": sha256((private / "feasibility-witnesses.json").read_bytes()).hexdigest()}
    assert (private.stat().st_mode & 0o777) == 0o700
    assert ((private / "feasibility-witnesses.json").stat().st_mode & 0o777) == 0o600
    assert all("private-answer-" not in path.read_text() for path in public.iterdir())


def test_seal_rejects_witnesses_inside_repo(tmp_path):
    with pytest.raises(ValueError, match="outside the repository"):
        protocol.freeze(tmp_path / "public", tmp_path, witness_dir=tmp_path / "private", prove=lambda spec: None)


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_placement_ablation_keeps_model_circuit_and_board(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from power_pcb_find_designs import _initial
    from power_pcb_placement_ablation import place_model_circuit

    from power_pcb.schema import parse_design_json
    from power_pcb.scoring import evaluate_design

    spec = get_seed_specs()[0]
    original = {**_initial(spec), "board_w_mm": 28, "board_h_mm": 21, "placements": {}}
    answer = json.dumps(original)
    assert parse_design_json(answer, strict=True)[0] is None
    search, assisted = place_model_circuit(spec, answer, seed=42, attempts=8, seconds=3)
    assert 0 < search["attempted"] <= 8 and assisted is not None
    result = evaluate_design(spec, assisted, strict=True, backend="ngspice")
    assert result.geometry is not None and result.geometry.drc_passed
    assert {key: json.loads(assisted)[key] for key in original if key != "placements"} == {
        key: original[key] for key in original if key != "placements"
    }


def test_placement_ablation_preserves_partial_output_and_reuses_complete_results(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import power_pcb_placement_ablation as ablation

    model = "epoch-1"
    spec = get_seed_specs()[0]
    (tmp_path / "manifest.json").write_text("{}")
    development = tmp_path / "development" / model / spec.spec_id
    development.mkdir(parents=True)
    answer = development / "answer.txt"
    answer.write_text("initial answer")
    incomplete = tmp_path / "placement-ablation" / model
    incomplete.mkdir(parents=True)
    (incomplete / "partial-evidence.txt").write_text("must be retained")
    monkeypatch.setattr(ablation, "frozen_manifest", lambda root: {"protocol_version": 2})
    monkeypatch.setattr(ablation, "development_specs_from_manifest", lambda root, manifest: [spec])
    monkeypatch.setattr(ablation, "ProcessPoolExecutor", ThreadPoolExecutor)
    seen = []

    def compare(specification, original, target, *args):
        seen.append((specification.spec_id, original))
        return {"model-only": {"status": "scored", "stages": {}, "score": 0.0}}

    monkeypatch.setattr(ablation, "compare_case", compare)
    args = {"attempts": 10, "seconds": 1, "workers": 1, "seed": 42}
    original = ablation.run(tmp_path, model, **args)
    assert ablation.run(tmp_path, model, **args) == original
    assert seen == [(spec.spec_id, "initial answer")]
    assert len(list(incomplete.parent.glob(".epoch-1-incomplete-*/partial-evidence.txt"))) == 1
    answer.write_text("changed answer")
    with pytest.raises(ValueError, match="different inputs"):
        ablation.run(tmp_path, model, **args)
