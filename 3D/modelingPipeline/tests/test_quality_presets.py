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
    # fusing at ~half size kept as much relief and fits in memory
    assert a.fusion_max_image_size == 2016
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


def test_fusion_size_fits_the_budget(mvs):
    sizes = [(4032, 3024)] * 200
    full = 4032 * 3024 * 200 * mvs.FUSION_BYTES_PER_PIXEL
    assert mvs.fusion_size_for_budget(sizes, 4032, full * 1.01) == 4032   # fits: unchanged
    budget = 16 * 1024 ** 3 * mvs.FUSION_BUDGET_SHARE                    # the desktop's 16 GB cache
    got = mvs.fusion_size_for_budget(sizes, 16384, budget)
    assert got < 4032

    def need(m):
        f = min(1, m / 4032)
        return (4032 * f) * (3024 * f) * 200 * mvs.FUSION_BYTES_PER_PIXEL
    assert need(got) <= budget < need(got + 1)                           # largest size that fits
    assert mvs.fusion_size_for_budget(sizes, 2016, budget) == 2016       # sharp's 200-view case fits
    assert mvs.fusion_size_for_budget([], 2016, 1.0) == 2016             # nothing to measure
    assert mvs.fusion_size_for_budget(sizes, 2016, 0) == 2016            # unknown budget


def test_fit_fusion_size_reads_the_workspace(mvs, tmp_path):
    from PIL import Image
    ws = tmp_path / "dense"
    (ws / "images" / "cam1").mkdir(parents=True)
    for i in range(3):
        Image.new("RGB", (400, 300)).save(ws / "images" / "cam1" / f"{i:04d}.jpg")
    assert mvs.fit_fusion_size(ws, 400, 1, True) == 400             # 1 GB is plenty
    per_full = 4000 * 3000 * mvs.FUSION_BYTES_PER_PIXEL * 3
    got = mvs.fusion_size_for_budget([(4000, 3000)] * 3, 4000, per_full / 4)
    assert 1990 <= got <= 2000                                      # half the side = a quarter of the pixels
    assert mvs.fusion_size_for_budget([(4000, 3000)] * 3, 4000, 1.0) == 256   # never below 256 px


def test_dense_speed_defaults_keep_colmap_behaviour(mvs, monkeypatch):
    monkeypatch.delenv("FIPMESH_COLMAP_PATCH_GEOM_CONSISTENCY", raising=False)
    monkeypatch.delenv("FIPMESH_COLMAP_PATCH_MAX_SRC_IMAGES", raising=False)
    assert mvs.dense_speed_config() == (True, 0)
    monkeypatch.setenv("FIPMESH_COLMAP_PATCH_GEOM_CONSISTENCY", "0")
    monkeypatch.setenv("FIPMESH_COLMAP_PATCH_MAX_SRC_IMAGES", "10")
    assert mvs.dense_speed_config() == (False, 10)


def test_limit_source_images(mvs, tmp_path):
    stereo = tmp_path / "stereo"
    stereo.mkdir()
    cfg = stereo / "patch-match.cfg"
    cfg.write_text("cam1/0001.jpg\n__auto__, 20\ncam1/0003.jpg\n__auto__, 5\n"
                   "cam2/0001.jpg\na.jpg, b.jpg, c.jpg\n")
    assert mvs.limit_source_images(tmp_path, 10) == 3
    assert cfg.read_text().splitlines() == [
        "cam1/0001.jpg", "__auto__, 10", "cam1/0003.jpg", "__auto__, 5",
        "cam2/0001.jpg", "a.jpg, b.jpg, c.jpg"]
    assert mvs.limit_source_images(tmp_path, 2) == 3
    assert cfg.read_text().splitlines()[5] == "a.jpg, b.jpg"
    assert mvs.limit_source_images(tmp_path / "missing", 2) == 0


def test_dense_speed_settings_reach_the_env():
    s = S.Settings.defaults()
    env = colmap_env(s, {})
    assert env["FIPMESH_COLMAP_PATCH_GEOM_CONSISTENCY"] == "1"
    assert env["FIPMESH_COLMAP_PATCH_MAX_SRC_IMAGES"] == "0"
    s.update(patch_geom_var=False, patch_src_var=10)
    env = colmap_env(s, {})
    assert env["FIPMESH_COLMAP_PATCH_GEOM_CONSISTENCY"] == "0"
    assert env["FIPMESH_COLMAP_PATCH_MAX_SRC_IMAGES"] == "10"
