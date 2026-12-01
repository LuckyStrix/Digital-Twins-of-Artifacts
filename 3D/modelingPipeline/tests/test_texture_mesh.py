"""Photo texture: a striped plane photographed by a pinhole camera must come back striped."""
import importlib.util
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

o3d = pytest.importorskip("open3d")
cv2 = pytest.importorskip("cv2")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scale.colmap_model import Camera, Image  # noqa: E402

SRC = ROOT / "src" / "texture_mesh.py"


@pytest.fixture(scope="module")
def tm():
    spec = importlib.util.spec_from_file_location("texture_mesh", SRC)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["texture_mesh"] = mod
    spec.loader.exec_module(mod)
    return mod


F_PX, W, H, DIST, PERIOD = 800.0, 640, 480, 100.0, 4.0   # mm; stripes 2 mm wide


def _stripe(x):
    return np.where(np.floor(x / (PERIOD / 2)).astype(np.int64) % 2 == 0, 220, 40)


def _plane(n=20, half=20.0):
    """Grid on z=0 facing -z (towards a camera at z = -DIST)."""
    xs = np.linspace(-half, half, n + 1)
    X, Y = np.meshgrid(xs, xs)
    V = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    tris = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            b, c, d = a + 1, a + n + 1, a + n + 2
            tris += [[a, c, b], [b, c, d]]       # winding: normal -z
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(np.array(tris)))
    m.compute_triangle_normals()
    m.compute_vertex_normals()
    assert np.asarray(m.triangle_normals)[:, 2].max() < 0
    return m


def _photo(path: Path):
    u = np.arange(W) + 0.5
    X = (u - W / 2) * DIST / F_PX
    row = _stripe(X).astype(np.uint8)
    img = np.zeros((H, W, 3), np.uint8)
    img[:, :, 2] = row[None, :]                  # red channel (BGR on disk)
    img[:, :, 1] = 90
    img[:, :, 0] = 90
    cv2.imwrite(str(path), img)


def _view(tm, path: Path, mesh_from_colmap=np.eye(4)):
    cam = Camera(1, "PINHOLE", W, H, [F_PX, F_PX, W / 2, H / 2])
    img = Image(1, np.array([1.0, 0, 0, 0]), np.array([0.0, 0.0, DIST]), 1, path.name)
    return tm.View(path.name, path, cam, tm._PosedImage(img, np.linalg.inv(mesh_from_colmap)), F_PX)


def test_bake_reproduces_stripes(tm, tmp_path):
    photo = tmp_path / "p.png"
    _photo(photo)
    mesh = _plane()
    views = [_view(tm, photo)]
    uv = tm.unwrap(mesh, 1024, 1)
    face_id, bary = tm.rasterize(uv, 1024)
    label, score = tm.select_views(mesh, views, 0.2, 2, 0.75)
    assert (label == 0).all()
    tex, done = tm.bake(mesh, views, label, score, face_id, bary)
    assert done[face_id >= 0].all()

    V = np.asarray(mesh.vertices)
    F = np.asarray(mesh.triangles)
    ys, xs = np.nonzero(face_id >= 0)
    w = bary[ys, xs].astype(np.float64)
    tri = V[F[face_id[ys, xs]]]
    X = tri[:, 0] * (1 - w[:, :1] - w[:, 1:]) + tri[:, 1] * w[:, :1] + tri[:, 2] * w[:, 1:]
    # away from stripe edges (a pixel there blends both)
    frac = (X[:, 0] / (PERIOD / 2)) % 1.0
    clear = (frac > 0.2) & (frac < 0.8)
    want = _stripe(X[clear, 0])
    got = tex[ys[clear], xs[clear], 0].astype(np.int64)
    assert np.mean(np.abs(got - want) < 20) > 0.99


def test_pose_moves_cameras_with_mesh(tm, tmp_path):
    """Moving the mesh by a pose and the cameras by the same pose changes nothing."""
    photo = tmp_path / "p.png"
    _photo(photo)
    a = np.radians(30)
    pose = np.eye(4)
    pose[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    pose[:3, 3] = [5, -3, 12]
    mesh = _plane()
    mesh.transform(pose)
    mesh.compute_triangle_normals()
    views = [_view(tm, photo, mesh_from_colmap=pose)]
    label, _ = tm.select_views(mesh, views, 0.2, 0, 0.75)
    assert (label == 0).all()


def test_occluded_faces_get_no_view(tm, tmp_path):
    photo = tmp_path / "p.png"
    _photo(photo)
    mesh = _plane()
    blocker = _plane(n=2, half=5.0)
    blocker.translate((0, 0, -30))                # between camera and plane centre
    both = mesh + blocker
    both.compute_triangle_normals()
    label, _ = tm.select_views(both, [_view(tm, photo)], 0.2, 0, 0.75)
    C = np.asarray(both.vertices)[np.asarray(both.triangles)].mean(axis=1)
    hidden = (np.abs(C[:, 0]) < 2) & (np.abs(C[:, 1]) < 2) & (C[:, 2] > -1)
    assert hidden.any() and (label[hidden] == -1).all()


def test_glb_is_valid(tm, tmp_path):
    mesh = _plane(n=4)
    uv = tm.unwrap(mesh, 256, 1)
    tex = np.full((256, 256, 3), 128, np.uint8)
    out = tmp_path / "m.glb"
    tm.write_textured_glb(out, mesh, uv, tex, 0.001, 90)
    data = out.read_bytes()
    magic, ver, total = struct.unpack("<4sII", data[:12])
    assert magic == b"glTF" and ver == 2 and total == len(data)
    jlen = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20:20 + jlen])
    prim = doc["meshes"][0]["primitives"][0]
    assert set(prim["attributes"]) == {"POSITION", "NORMAL", "TEXCOORD_0"}
    pos = doc["accessors"][prim["attributes"]["POSITION"]]
    assert max(pos["max"]) <= 0.0201                # mm -> m
    assert doc["images"][0]["mimeType"] == "image/jpeg"
    loaded = o3d.io.read_triangle_mesh(str(out))
    assert len(loaded.triangles) == len(mesh.triangles)


def test_texture_cmd_sides(tmp_path):
    from pipeline.paths import SessionPaths
    from pipeline.runner import texture_cmd
    from pipeline.settings import REGISTRY
    s = {k.key: k.default for k in REGISTRY}
    s.update(output_var=str(tmp_path), side1_var="side1", side2_var="side2", r_photo_texture=True)
    paths = SessionPaths(s)
    for side in ("side1", "side2"):
        (paths.colmap_dir(side) / "sparse" / "0").mkdir(parents=True)
    mesh, pose, out = tmp_path / "m.ply", tmp_path / "p.json", tmp_path / "o.glb"
    # no Stage 3 transform yet: side 2 is left out rather than put in the wrong place
    cmd = texture_cmd(s, paths, mesh, pose, out, "mm")
    assert cmd.count("--side") == 1
    tf = paths.merged_ply().with_name("merged_fpfh_transform.json")
    tf.parent.mkdir(parents=True)
    tf.write_text(json.dumps(np.eye(4).tolist()))
    cmd = texture_cmd(s, paths, mesh, pose, out, "mm")
    assert cmd.count("--side") == 2 and str(tf) in cmd
    assert cmd[cmd.index("--unit-scale") + 1] == "0.001"


def test_seam_weights_single_view_inside_blend_at_seam(tm):
    mesh = _plane(n=10)
    F = np.asarray(mesh.triangles)
    C = np.asarray(mesh.vertices)[F].mean(axis=1)
    label = np.where(C[:, 0] < 0, 0, 1)
    score = np.ones((len(F), 2), dtype=np.float32)
    ef, ev, ec = tm._seam_weights(F, label, score)
    n_src = np.bincount(ef, minlength=len(F))
    far = np.abs(C[:, 0]) > 6
    assert (n_src[far] == 1).all()                      # inside a patch: one photo
    near = np.abs(C[:, 0]) < 1.5
    assert (n_src[near] == 2).all()                     # along the seam: both
    # a view the face can't use is never blended in
    score[:, 1] = 0
    ef, ev, ec = tm._seam_weights(F, label, score)
    assert (ev == 0).all()


def test_background_fill_is_never_sampled(tm, tmp_path):
    photo = tmp_path / "p.png"
    _photo(photo)
    im = cv2.imread(str(photo))
    im[:, : W // 2 + 40] = 0                            # left part is the black fill
    cv2.imwrite(str(photo), im)
    mesh = _plane()
    views = [_view(tm, photo)]
    uv = tm.unwrap(mesh, 512, 1)
    face_id, bary = tm.rasterize(uv, 512)
    label = np.zeros(len(mesh.triangles), dtype=np.int64)   # force the view everywhere
    score = np.ones((len(label), 1), dtype=np.float32)
    tex, done = tm.bake(mesh, views, label, score, face_id, bary)
    assert done.any() and (~done[face_id >= 0]).any()
    assert tex[done].max(axis=1).min() > 4


def test_photo_texture_is_on_by_default():
    from pipeline.settings import BY_KEY, PERSISTED_KEYS
    assert BY_KEY["r_photo_texture"].default is True
    assert {"r_photo_texture", "r_texture_size", "r_texture_faces"} <= set(PERSISTED_KEYS)


def test_web_version_is_smaller_and_textured(tm, tmp_path):
    photo = tmp_path / "p.png"
    _photo(photo)
    mesh_path = tmp_path / "m.ply"
    o3d.io.write_triangle_mesh(str(mesh_path), _plane(n=30))
    a = tm.parse_args(["--mesh", str(mesh_path), "--side", "ws", "imgs", "--out", str(tmp_path / "big.glb"),
                       "--faces", "0", "--size", "512", "--web-out", str(tmp_path / "web.glb"),
                       "--web-faces", "400", "--web-size", "256", "--uv-partitions", "1"])
    views = [_view(tm, photo)]
    big = tm.prepare_mesh(mesh_path, a.faces)
    tm.bake_variant(big, views, a, a.out, a.size, a.jpeg_quality)
    web = tm.prepare_mesh(big, a.web_faces)
    assert len(web.triangles) <= 400 < len(big.triangles)
    n = tm.bake_variant(web, views, a, a.web_out, a.web_size, a.web_jpeg_quality)
    assert 0 < n < (tmp_path / "big.glb").stat().st_size
    loaded = o3d.io.read_triangle_mesh(str(a.web_out))
    assert loaded.has_triangle_uvs() and len(loaded.triangles) == len(web.triangles)


def test_texture_cmd_web_version(tmp_path):
    from pipeline.paths import SessionPaths
    from pipeline.runner import texture_cmd
    from pipeline.settings import REGISTRY
    s = {k.key: k.default for k in REGISTRY}
    s.update(output_var=str(tmp_path), side1_var="side1", side2_var="")
    paths = SessionPaths(s)
    (paths.colmap_dir("side1") / "sparse" / "0").mkdir(parents=True)
    out = tmp_path / "model_textured.glb"
    cmd = texture_cmd(s, paths, tmp_path / "m.ply", tmp_path / "p.json", out, "mm")
    assert cmd[cmd.index("--web-out") + 1] == str(tmp_path / "model_textured_simplified.glb")
    assert cmd[cmd.index("--web-faces") + 1] == "100000"
    s["r_texture_web_faces"] = 0
    assert "--web-out" not in texture_cmd(s, paths, tmp_path / "m.ply", tmp_path / "p.json", out, "mm")
