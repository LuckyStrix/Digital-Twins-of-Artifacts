"""alignment/run.py --init-transform: a known B->A transform passes through unchanged."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

o3d = pytest.importorskip("open3d")
ALIGN = Path(__file__).resolve().parent.parent / "alignment"


def test_init_transform_round_trip(tmp_path):
    box = o3d.geometry.TriangleMesh.create_box(0.05, 0.03, 0.01).subdivide_midpoint(4)
    a = box.sample_points_uniformly(5000)
    W = np.eye(4)
    W[:3, :3] = o3d.geometry.get_rotation_matrix_from_xyz((0.1, -0.2, 0.3))
    W[:3, 3] = [0.01, -0.02, 0.005]
    b = o3d.geometry.PointCloud(a)
    b.transform(np.linalg.inv(W))                       # so B->A is W
    o3d.io.write_point_cloud(str(tmp_path / "a.ply"), a)
    o3d.io.write_point_cloud(str(tmp_path / "b.ply"), b)
    (tmp_path / "w.json").write_text(json.dumps(W.tolist()))
    r = subprocess.run([sys.executable, "run.py", str(tmp_path / "a.ply"), str(tmp_path / "b.ply"),
                        "-o", str(tmp_path / "m.ply"), "--init-transform", str(tmp_path / "w.json")],
                       cwd=ALIGN, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "method search skipped" in r.stdout
    out = np.asarray(json.loads((tmp_path / "m_transform.json").read_text()))
    assert np.allclose(out, W, atol=1e-9)
