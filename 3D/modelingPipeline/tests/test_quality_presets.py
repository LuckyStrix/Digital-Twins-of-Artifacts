"""COLMAP quality presets, in particular `sharp` (full-size dense stereo)."""

import importlib.util
import sys

import pytest

from pipeline import SCRIPT_DIR
from pipeline import settings as S
from pipeline.options import COLMAP_QUALITIES
from pipeline.runner import colmap_env


@pytest.fixture(scope="module")
def mvs():
    spec = importlib.util.spec_from_file_location("run_colmap_mvs_presets",
                                                  SCRIPT_DIR / "src" / "run_colmap_mvs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _args(mvs, monkeypatch, quality, *extra):
    for k in list(__import__("os").environ):
        if k.startswith("FIPMESH_COLMAP_"):
            monkeypatch.delenv(k)
    monkeypatch.setattr(sys, "argv", ["run_colmap_mvs.py", "--images", "i", "--workspace", "w",
                                      "--dense-cloud-out", "o.ply", "--quality", quality, *extra])
    args = mvs.parse_args()
    mvs.apply_quality_preset(args)
    return args


def test_sharp_is_offered_everywhere(mvs, monkeypatch):
    assert "sharp" in COLMAP_QUALITIES
    s = S.Settings.defaults()
    s["quality_var"] = "sharp"
    assert colmap_env(s, {})["FIPMESH_COLMAP_QUALITY"] == "sharp"
    _args(mvs, monkeypatch, "sharp")                  # the script's CLI accepts it


def test_sharp_runs_dense_stereo_at_full_size(mvs, monkeypatch):
    a = _args(mvs, monkeypatch, "sharp")
    # Larger than any camera's photos, so nothing is downscaled; the script
    # clamps to >= 256, so "no limit" must be a large number, not -1.
    assert a.patch_match_max_image_size >= 16384
    assert a.fusion_max_image_size == a.patch_match_max_image_size
    # medium's matching (wider windows / more iterations smoothed more and cost more)
    m = _args(mvs, monkeypatch, "medium")
    for k in ("patch_match_window_radius", "patch_match_num_samples", "patch_match_num_iterations",
              "patch_match_filter_min_ncc", "patch_match_filter_min_consistent"):
        assert getattr(a, k) == getattr(m, k), k
    # tighter fusion than medium
    assert a.fusion_max_depth_error < m.fusion_max_depth_error
    assert a.fusion_max_reproj_error < m.fusion_max_reproj_error
    assert a.fusion_min_num_pixels <= m.fusion_min_num_pixels


def test_explicit_option_beats_the_preset(mvs, monkeypatch):
    a = _args(mvs, monkeypatch, "sharp", "--patch-match-max-image-size", "3000")
    assert a.patch_match_max_image_size == 3000


@pytest.mark.parametrize("q", ["low", "medium", "high", "extreme"])
def test_other_presets_unchanged(mvs, monkeypatch, q):
    expected = {"low": 1200, "medium": 1600, "high": 2400, "extreme": 3000}[q]
    assert _args(mvs, monkeypatch, q).patch_match_max_image_size == expected
