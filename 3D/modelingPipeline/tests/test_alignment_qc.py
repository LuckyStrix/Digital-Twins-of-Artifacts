"""Stage 3's pose choice (silhouette veto) and Stage 4's automatic re-alignment."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import RecordingRunner

ALIGN = Path(__file__).resolve().parent.parent / "alignment"


# ── Stage 4: misalignment check + one retry ──────────────────────────────────

class QcRunner(RecordingRunner):
    """Fakes reconstruct_mesh (writes the next qc value) and alignment/run.py
    (writes a new merged cloud + transform)."""

    def __init__(self, settings, qc_values):
        super().__init__(settings)
        self.qc_values = list(qc_values)

    def _run_proc(self, cmd, cwd, env=None, on_line=None):
        rc = super()._run_proc(cmd, cwd, env, on_line)
        cmd = [str(c) for c in cmd]
        if any(c.endswith("reconstruct_mesh.py") for c in cmd):
            out = Path(cmd[cmd.index("--output") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.with_name(out.stem + "_qc.json").write_text(
                json.dumps({"filled_patch_pct": self.qc_values.pop(0)}))
        elif any(c.endswith("run.py") for c in cmd):
            merged = Path(cmd[cmd.index("-o") + 1])
            merged.write_bytes(b"ply retry")
            merged.with_name(merged.stem + "_transform.json").write_text("[[2]]")
        return rc


@pytest.fixture
def s(settings, two_side_scan, tmp_path):
    settings["input_var"] = str(two_side_scan)
    settings["output_var"] = str(tmp_path / "out")
    return settings


@pytest.fixture
def two_sided(s, tmp_path):
    out = tmp_path / "out"
    for side in ("side1", "side2"):
        (out / f"colmap_{side}").mkdir(parents=True)
        (out / f"colmap_{side}" / "fused.ply").write_bytes(b"ply")
    (out / "aligned_cloud").mkdir()
    (out / "aligned_cloud" / "merged_fpfh.ply").write_bytes(b"ply first")
    (out / "aligned_cloud" / "merged_fpfh_transform.json").write_text("[[1]]")
    s["r_photo_texture"] = False
    return out


def _kinds(r):
    return ["recon" if any(c.endswith("reconstruct_mesh.py") for c in cmd) else "align"
            for cmd, _, _ in r.calls]


def test_good_mesh_is_not_rechecked(s, two_sided):
    r = QcRunner(s, [12.0])
    assert r.execute_stage(3)
    assert _kinds(r) == ["recon"]


def test_misaligned_mesh_is_realigned_once(s, two_sided):
    r = QcRunner(s, [60.0, 8.0])
    assert r.execute_stage(3)
    assert _kinds(r) == ["recon", "align", "recon"]
    align_cmd = r.calls[1][0]
    excl = align_cmd[align_cmd.index("--exclude-transform") + 1]
    assert excl.endswith("merged_fpfh_transform_attempt1.json")
    ac = two_sided / "aligned_cloud"
    assert (ac / "merged_fpfh.ply").read_bytes() == b"ply retry"
    assert (ac / "merged_fpfh_transform_attempt1.json").read_text() == "[[1]]"
    assert not (two_sided / "recon_attempt1").exists()
    assert any("Re-alignment fixed it" in t for t, _ in r.logs)


def test_worse_retry_keeps_the_first_attempt(s, two_sided):
    r = QcRunner(s, [60.0, 70.0])
    assert r.execute_stage(3)
    ac = two_sided / "aligned_cloud"
    assert (ac / "merged_fpfh.ply").read_bytes() == b"ply first"
    assert (ac / "merged_fpfh_transform.json").read_text() == "[[1]]"
    assert not list(ac.glob("*_attempt1*")) and not (two_sided / "recon_attempt1").exists()
    qc = json.loads((two_sided / "recon" / "recon_mesh_recon_qc.json").read_text())
    assert qc["filled_patch_pct"] == 60.0
    assert any("keeping the first attempt" in t for t, _ in r.logs)


def test_check_can_be_turned_off(s, two_sided):
    s["align_qc_var"] = False
    r = QcRunner(s, [60.0])
    assert r.execute_stage(3)
    assert _kinds(r) == ["recon"]


# ── Stage 3: silhouette veto in the pose choice ──────────────────────────────

@pytest.fixture
def run_mod(monkeypatch):
    monkeypatch.syspath_prepend(str(ALIGN))
    sys.modules.pop("run", None)
    import run
    return run


def _cand(align, name, closed, detail):
    return align.Candidate(name, np.eye(4) * (1 + len(name)), 0.5, 1.0, closed, detail, 1.0)


def test_silhouette_veto_beats_a_higher_detail_wrong_pose(run_mod, monkeypatch):
    import align
    right = _cand(align, "open[right]", 0.97, 0.26)
    wrong = _cand(align, "fpfh[wrong]", 0.93, 0.35)        # wins on detail alone
    results = {"opening": SimpleNamespace(method="opening", refined=[right]),
               "fpfh": SimpleNamespace(method="fpfh", refined=[wrong])}
    sil = {"open[right]": 0.0, "fpfh[wrong]": 0.08}
    monkeypatch.setattr(align, "load_side_views", lambda p: object())
    monkeypatch.setattr(align, "colour_error", lambda *a, **k: (0.09, 100))
    monkeypatch.setattr(align, "silhouette_error",
                        lambda A, B, T, va, vb: sil[next(c.name for c in (right, wrong) if c.T is T)])
    A = B = SimpleNamespace(extent=100.0, is_mesh=False, path="x/fused.ply")
    best = run_mod.choose(results, A, B, voxel=1.0, log=lambda *a: None)
    assert best.method == "opening"
    # without the outlines (no dense workspace) it falls back to detail
    monkeypatch.setattr(align, "silhouette_error", lambda *a: float("nan"))
    assert run_mod.choose(results, A, B, voxel=1.0, log=lambda *a: None).method == "fpfh"
