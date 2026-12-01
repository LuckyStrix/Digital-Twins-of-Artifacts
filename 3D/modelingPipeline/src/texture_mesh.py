#!/usr/bin/env python3
"""Photo texture for a reconstructed mesh.

Vertex colours can only be as sharp as the mesh is dense, and they come from
the fused cloud, which was built from images shrunk to the dense-stereo size.
This bakes the full-size processed photos onto a decimated copy of the mesh
instead, so ink lines stay as sharp as the photos without the cost of
full-size dense stereo.

Steps:
  1. decimate the Stage 4 mesh and unwrap it (UVAtlas charts),
  2. rasterize the charts: each texel gets a face and a 3D point,
  3. pick one photo per face: the visible view that sees it most densely
     (projected pixel area), then smooth the choice so neighbouring faces
     share views where that costs little, which keeps seams few,
  4. copy each texel's colour from its face's photo (bilinear, with the
     COLMAP camera's own distortion), fading between the two photos over
     the faces along a seam, never sampling the photos' black background
     fill, and bleed colour into the gutters,
  5. write a GLB with the texture embedded.

With --web-out it repeats 1-5 on a smaller copy of the mesh and a smaller
texture, for a GLB under the website's 25 MiB per-file limit. Baking that
from the photos again (rather than shrinking the big texture) keeps it as
sharp as its own resolution allows.

Cameras come from each side's scaled COLMAP model. Side 2's cameras are moved
by Stage 3's B->A transform, and both sides by Stage 4's pose transform
(``<mesh>_pose.json``), so they line up with the mesh Stage 4 wrote.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scale.colmap_model import camera_matrix_and_dist, project, read_model_txt  # noqa: E402

_T0 = time.time()


def log(msg: str) -> None:
    print(f"[texture {time.time() - _T0:7.1f}s] {msg}", flush=True)


# ── cameras ───────────────────────────────────────────────────────────────────

@dataclass
class View:
    name: str
    path: Path
    cam: object          # scale.colmap_model.Camera
    img: object          # scale.colmap_model.Image, posed in the mesh's frame
    focal: float


class _PosedImage:
    """A COLMAP Image whose world is the mesh frame: cam_from_mesh = cam_from_colmap @ colmap_from_mesh."""

    def __init__(self, img, colmap_from_mesh: np.ndarray):
        R0 = img.R
        t0 = np.asarray(img.tvec, dtype=np.float64)
        self.R = R0 @ colmap_from_mesh[:3, :3]
        self.tvec = R0 @ colmap_from_mesh[:3, 3] + t0
        self.name = img.name

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.tvec


def _sparse_model_dir(workspace: Path) -> Path:
    sparse = workspace / "sparse"
    models = sorted(p for p in sparse.iterdir() if p.is_dir() and p.name.isdigit()) if sparse.is_dir() else []
    if not models:
        raise FileNotFoundError(f"no sparse model under {sparse}")
    return models[0]


def load_side_views(colmap_bin: str, workspace: Path, image_root: Path,
                    mesh_from_colmap: np.ndarray) -> list[View]:
    model_dir = _sparse_model_dir(workspace)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([colmap_bin, "model_converter", "--input_path", str(model_dir),
                        "--output_path", tmp, "--output_type", "TXT"],
                       check=True, stdout=subprocess.DEVNULL)
        model = read_model_txt(Path(tmp))
    colmap_from_mesh = np.linalg.inv(mesh_from_colmap)
    views = []
    missing = 0
    for img in sorted(model.images.values(), key=lambda i: i.name):
        path = image_root / img.name
        if not path.is_file():
            missing += 1
            continue
        cam = model.cameras[img.camera_id]
        K, _ = camera_matrix_and_dist(cam)
        views.append(View(img.name, path, cam, _PosedImage(img, colmap_from_mesh),
                          float(0.5 * (K[0, 0] + K[1, 1]))))
    log(f"{workspace.name}: {len(views)} views ({missing} images not found under {image_root})")
    return views


# ── mesh + UVs ────────────────────────────────────────────────────────────────

def prepare_mesh(path_or_mesh, target_faces: int) -> o3d.geometry.TriangleMesh:
    """Load (or copy) a mesh, decimate it to `target_faces` and clean it up for UVAtlas."""
    if isinstance(path_or_mesh, o3d.geometry.TriangleMesh):
        mesh = o3d.geometry.TriangleMesh(path_or_mesh)
    else:
        mesh = o3d.io.read_triangle_mesh(str(path_or_mesh))
        log(f"loaded {Path(path_or_mesh).name}: {len(mesh.triangles):,} faces")
    if target_faces and len(mesh.triangles) > target_faces:
        mesh = mesh.simplify_quadric_decimation(int(target_faces))
        log(f"decimated to {len(mesh.triangles):,} faces")
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    return mesh


def unwrap(mesh: o3d.geometry.TriangleMesh, size: int, partitions: int) -> np.ndarray:
    """Per-corner UVs (F,3,2) in [0,1], row 0 of the texture at v = 0."""
    t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    t.compute_uvatlas(size=size, gutter=4.0, max_stretch=0.1667,
                      parallel_partitions=max(1, partitions))
    uv = t.triangle.texture_uvs.numpy().reshape(-1, 3, 2).astype(np.float64)
    log(f"UV atlas: {len(uv):,} faces, {partitions} partitions")
    return uv


# ── rasterization in UV space ─────────────────────────────────────────────────

def rasterize(uv: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Face id per texel (-1 = empty) and barycentrics (S,S,2: weights of corners 1, 2)."""
    face_id = np.full((size, size), -1, dtype=np.int32)
    bary = np.zeros((size, size, 2), dtype=np.float32)
    P = uv * size - 0.5                                 # texel centers at integers
    lo = np.floor(P.min(axis=1)).astype(np.int64)
    hi = np.ceil(P.max(axis=1)).astype(np.int64)
    ext = np.maximum(hi - lo + 1, 1).max(axis=1)
    bucket = np.maximum(1, 2 ** np.ceil(np.log2(ext))).astype(np.int64)
    for B in np.unique(bucket):
        idx = np.nonzero(bucket == B)[0]
        gy, gx = np.mgrid[0:B, 0:B]
        gx = gx.ravel(); gy = gy.ravel()
        step = max(1, int(2e7 // (B * B)))
        for s in range(0, len(idx), step):
            f = idx[s:s + step]
            x = lo[f, 0][:, None] + gx[None, :]
            y = lo[f, 1][:, None] + gy[None, :]
            a, b, c = P[f, 0], P[f, 1], P[f, 2]
            v0 = b - a; v1 = c - a
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            ok_den = np.abs(den) > 1e-12
            den = np.where(ok_den, den, 1.0)[:, None]
            px = x - a[:, 0][:, None]; py = y - a[:, 1][:, None]
            w1 = (px * v1[:, 1][:, None] - v1[:, 0][:, None] * py) / den
            w2 = (v0[:, 0][:, None] * py - px * v0[:, 1][:, None]) / den
            eps = -1e-4
            inside = (w1 >= eps) & (w2 >= eps) & (w1 + w2 <= 1 - eps) & ok_den[:, None]
            inside &= (x >= 0) & (y >= 0) & (x < size) & (y < size)
            r, k = np.nonzero(inside)
            face_id[y[r, k], x[r, k]] = f[r]
            bary[y[r, k], x[r, k], 0] = w1[r, k]
            bary[y[r, k], x[r, k], 1] = w2[r, k]
    filled = int((face_id >= 0).sum())
    log(f"rasterized {filled:,} texels ({100.0 * filled / size / size:.0f}% of the atlas)")
    return face_id, bary


# ── view selection ────────────────────────────────────────────────────────────

def _is_background(view: View, uv_px: np.ndarray) -> np.ndarray:
    """True where the processed photo is the flat black fill at these pixels."""
    im = cv2.imread(str(view.path), cv2.IMREAD_COLOR)
    if im is None:
        return np.ones(len(uv_px), dtype=bool)
    x = np.clip(np.round(uv_px[:, 0] - 0.5).astype(np.int64), 0, im.shape[1] - 1)
    y = np.clip(np.round(uv_px[:, 1] - 0.5).astype(np.int64), 0, im.shape[0] - 1)
    return im[y, x].max(axis=1) <= 4


def select_views(mesh: o3d.geometry.TriangleMesh, views: list[View],
                 min_cos: float, smooth_iters: int, keep_ratio: float) -> np.ndarray:
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.triangles, dtype=np.int64)
    N = np.asarray(mesh.triangle_normals, dtype=np.float64)
    tri = V[F]
    C = tri.mean(axis=1)
    edge = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1).mean()
    # sample points: centroid + corners pulled 70% toward it
    S = np.concatenate([C[:, None], C[:, None] + 0.7 * (tri - C[:, None])], axis=1)   # (F,4,3)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    nF, nV = len(F), len(views)
    score = np.zeros((nF, nV), dtype=np.float32)
    for vi, view in enumerate(views):
        cc = view.img.center
        d = cc[None, :] - C
        dist = np.linalg.norm(d, axis=1)
        cos = np.einsum("ij,ij->i", N, d) / np.maximum(dist, 1e-12)
        cand = np.nonzero(cos > min_cos)[0]
        if len(cand) == 0:
            continue
        pts = S[cand].reshape(-1, 3)
        uvp, z = project(view.cam, view.img, pts)
        w, h = view.cam.width, view.cam.height
        inb = (z > 0) & (uvp[:, 0] >= 2) & (uvp[:, 1] >= 2) & (uvp[:, 0] < w - 2) & (uvp[:, 1] < h - 2)
        inb = inb.reshape(-1, 4).all(axis=1)
        cand = cand[inb]
        if len(cand) == 0:
            continue
        # occlusion: rays from each sample point (nudged off the surface) to the camera
        p = S[cand].reshape(-1, 3) + np.repeat(N[cand], 4, axis=0) * (0.05 * edge)
        dirv = cc[None, :] - p
        L = np.linalg.norm(dirv, axis=1)
        rays = np.concatenate([p, dirv / L[:, None]], axis=1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        vis = ~(hit < L * 0.999)
        vis = vis.reshape(-1, 4).all(axis=1)
        cand = cand[vis]
        if len(cand) == 0:
            continue
        uvp, z = project(view.cam, view.img, S[cand].reshape(-1, 3))
        bg = _is_background(view, uvp).reshape(-1, 4).all(axis=1)
        cand = cand[~bg]
        z = z.reshape(-1, 4)[~bg, 0]
        # projected pixel density of the face: cos / depth^2 (x f^2)
        score[cand, vi] = (cos[cand] * (view.focal / z) ** 2).astype(np.float32)
        if (vi + 1) % 25 == 0 or vi + 1 == nV:
            log(f"view scoring {vi + 1}/{nV}")

    label = score.argmax(axis=1).astype(np.int64)
    best = score[np.arange(nF), label]
    label[best <= 0] = -1
    log(f"faces with no usable view: {int((label < 0).sum()):,} of {nF:,}")

    # smoothing: adopt a label two neighbours agree on if it's nearly as good
    adj = _face_neighbours(F)
    for it in range(smooth_iters):
        nl = np.where(adj >= 0, label[np.maximum(adj, 0)], -1)    # (F,3)
        cand = np.where((nl[:, 0] == nl[:, 1]) | (nl[:, 0] == nl[:, 2]), nl[:, 0],
                        np.where(nl[:, 1] == nl[:, 2], nl[:, 1], -1))
        ok = (cand >= 0) & (cand != label)
        f = np.nonzero(ok)[0]
        good = score[f, cand[f]] >= keep_ratio * best[f]
        label[f[good]] = cand[f[good]]
        log(f"smoothing pass {it + 1}: {int(good.sum()):,} faces relabelled")
    used = np.unique(label[label >= 0])
    log(f"views used: {len(used)} of {nV}")
    return label, score


def _face_neighbours(F: np.ndarray) -> np.ndarray:
    """(F,3) index of the face across each edge, -1 if none (or non-manifold)."""
    nF = len(F)
    e = np.stack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=1).reshape(-1, 2)
    e = np.sort(e, axis=1)
    key = e[:, 0] * (int(F.max()) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    ks = key[order]
    adj = np.full(nF * 3, -1, dtype=np.int64)
    same = np.nonzero(ks[1:] == ks[:-1])[0]
    a, b = order[same], order[same + 1]
    adj[a] = b // 3
    adj[b] = a // 3
    return adj.reshape(nF, 3)


# ── colour sampling ───────────────────────────────────────────────────────────

def _seam_weights(F: np.ndarray, label: np.ndarray, score: np.ndarray, top: int = 3):
    """Per face, the views to blend and each one's weight at the face's corners.

    A corner's weight for view v is the share of the corner vertex's faces
    labelled v, so inside a patch a texel uses only the patch's photo, and
    across a seam the two photos fade into each other over one face instead
    of switching at a triangle edge. (face, view) pairs the face can't use
    (occluded, background, too oblique) are dropped; the face's own label is
    always kept so every labelled face has a source.
    Returns (face, view, coeff (M,3)) sorted by face."""
    nF = len(F)
    corner_v = F.reshape(-1)
    corner_l = np.repeat(label, 3)
    ok = corner_l >= 0
    nL = score.shape[1] + 1
    key = corner_v[ok].astype(np.int64) * nL + corner_l[ok]
    uk, cnt = np.unique(key, return_counts=True)
    vtx, lab = uk // nL, uk % nL
    tot = np.bincount(vtx, weights=cnt, minlength=int(F.max()) + 1)
    frac = cnt / tot[vtx]
    # keep each vertex's `top` most common labels
    order = np.lexsort((-frac, vtx))
    vtx, lab, frac = vtx[order], lab[order], frac[order]
    first = np.r_[0, np.nonzero(np.diff(vtx))[0] + 1]
    rank = np.arange(len(vtx)) - np.repeat(first, np.diff(np.r_[first, len(vtx)]))
    keep = rank < top
    vtx, lab, frac = vtx[keep], lab[keep], frac[keep]
    start = np.full(int(F.max()) + 2, 0, dtype=np.int64)
    np.add.at(start, vtx + 1, 1)
    start = np.cumsum(start)
    # expand per face corner: (face, corner, view, frac)
    rows_f, rows_c, rows_v, rows_w = [], [], [], []
    for c in range(3):
        v = F[:, c]
        n = start[v + 1] - start[v]
        fi = np.repeat(np.arange(nF), n)
        idx = np.repeat(start[v], n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
        rows_f.append(fi); rows_c.append(np.full(len(fi), c)); rows_v.append(lab[idx]); rows_w.append(frac[idx])
    lf = np.nonzero(label >= 0)[0]                      # the face's own label, tiny weight
    for c in range(3):
        rows_f.append(lf); rows_c.append(np.full(len(lf), c)); rows_v.append(label[lf])
        rows_w.append(np.full(len(lf), 1e-3))
    f = np.concatenate(rows_f); c = np.concatenate(rows_c)
    v = np.concatenate(rows_v); w = np.concatenate(rows_w)
    usable = score[f, v] > 0
    f, c, v, w = f[usable], c[usable], v[usable], w[usable]
    key = f.astype(np.int64) * nL + v
    uk, inv = np.unique(key, return_inverse=True)
    coeff = np.zeros((len(uk), 3), dtype=np.float32)
    np.add.at(coeff, (inv, c), w)
    return (uk // nL).astype(np.int64), (uk % nL).astype(np.int64), coeff


def _bad_pixels(im: np.ndarray, grow: int = 3) -> np.ndarray:
    """The flat black fill of a processed photo, grown a few pixels so
    bilinear samples never mix it in."""
    bad = (im.max(axis=2) <= 4).astype(np.uint8)
    if grow > 0:
        bad = cv2.dilate(bad, np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    return bad.astype(bool)


def bake(mesh: o3d.geometry.TriangleMesh, views: list[View], label: np.ndarray,
         score: np.ndarray, face_id: np.ndarray, bary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    size = face_id.shape[0]
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.triangles, dtype=np.int64)
    ef, ev, ec = _seam_weights(F, label, score)
    log(f"blend sources: {len(ef):,} (face, photo) pairs for {int((label >= 0).sum()):,} faces")

    flat = face_id.reshape(-1)
    texels = np.nonzero(flat >= 0)[0].astype(np.int64)
    tf = flat[texels]
    # entries: every texel x every source of its face
    fstart = np.searchsorted(ef, np.arange(len(F) + 1))
    n = fstart[tf + 1] - fstart[tf]
    t_idx = np.repeat(texels, n)
    e_idx = np.repeat(fstart[tf], n) + (np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n))
    del n
    view_of = ev[e_idx]
    order = np.argsort(view_of, kind="stable")
    t_idx, e_idx, view_of = t_idx[order], e_idx[order], view_of[order]
    del order
    bounds = np.searchsorted(view_of, np.arange(len(views) + 1))
    log(f"blend samples: {len(t_idx):,} for {len(texels):,} texels")

    acc = np.zeros((size * size, 3), dtype=np.float32)
    wsum = np.zeros(size * size, dtype=np.float32)
    bflat = bary.reshape(-1, 2)
    for vi in range(len(views)):
        s, e = bounds[vi], bounds[vi + 1]
        if e <= s:
            continue
        view = views[vi]
        im = cv2.imread(str(view.path), cv2.IMREAD_COLOR)
        if im is None:
            continue
        bad = _bad_pixels(im)
        for c0 in range(s, e, 4_000_000):
            c1 = min(e, c0 + 4_000_000)
            tt, ee = t_idx[c0:c1], e_idx[c0:c1]
            w12 = bflat[tt].astype(np.float64)
            b3 = np.column_stack([1 - w12[:, 0] - w12[:, 1], w12])
            tri = V[F[ef[ee]]]
            X = np.einsum("nc,ncd->nd", b3, tri)
            uvp, _ = project(view.cam, view.img, X)
            wt = np.einsum("nc,nc->n", b3, ec[ee]).astype(np.float32)
            px = np.clip(np.round(uvp[:, 0] - 0.5).astype(np.int64), 0, im.shape[1] - 1)
            py = np.clip(np.round(uvp[:, 1] - 0.5).astype(np.int64), 0, im.shape[0] - 1)
            wt[bad[py, px]] = 0.0
            col = _sample(im, uvp)[:, ::-1].astype(np.float32)
            acc[tt] += col * wt[:, None]          # one entry per texel per view: no duplicates here
            wsum[tt] += wt
    done = wsum > 1e-6
    tex = np.zeros((size * size, 3), dtype=np.uint8)
    tex[done] = np.clip(acc[done] / wsum[done, None] + 0.5, 0, 255).astype(np.uint8)
    log(f"baked {int(done.sum()):,} texels from {len(views)} views "
        f"({int((flat >= 0).sum() - done.sum()):,} with no clean sample)")
    return tex.reshape(size, size, 3), done.reshape(size, size)


def _sample(im: np.ndarray, uv_px: np.ndarray) -> np.ndarray:
    """Bilinear colours (N,3, image channel order) at COLMAP pixel coords.
    remap wants maps under 32767 per side, so the list is laid out as rows."""
    n = len(uv_px)
    cols = 4096
    rows = -(-n // cols)
    pad = rows * cols - n
    mx = np.pad(uv_px[:, 0] - 0.5, (0, pad)).astype(np.float32).reshape(rows, cols)
    my = np.pad(uv_px[:, 1] - 0.5, (0, pad)).astype(np.float32).reshape(rows, cols)
    out = cv2.remap(im, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, 3)[:n]


def fill_from_vertex_colors(mesh, face_id, bary, tex, done) -> None:
    """Faces no photo sees (e.g. a flat back cap) keep their vertex colours."""
    if not mesh.has_vertex_colors():
        return
    ys, xs = np.nonzero((face_id >= 0) & ~done)
    if len(ys) == 0:
        return
    F = np.asarray(mesh.triangles, dtype=np.int64)
    VC = np.asarray(mesh.vertex_colors, dtype=np.float64)
    w = bary[ys, xs].astype(np.float64)
    c = VC[F[face_id[ys, xs]]]
    col = c[:, 0] * (1 - w[:, :1] - w[:, 1:]) + c[:, 1] * w[:, :1] + c[:, 2] * w[:, 1:]
    tex[ys, xs] = np.clip(col * 255.0 + 0.5, 0, 255).astype(np.uint8)
    done[ys, xs] = True


def bleed(tex: np.ndarray, done: np.ndarray, iters: int = 8) -> np.ndarray:
    """Spread colour a few texels into the empty gutters so filtering doesn't pull in black."""
    out = tex.astype(np.float32)
    m = done.astype(np.float32)
    k = np.ones((3, 3), np.float32)
    for _ in range(iters):
        num = cv2.filter2D(out * m[..., None], -1, k, borderType=cv2.BORDER_CONSTANT)
        den = cv2.filter2D(m, -1, k, borderType=cv2.BORDER_CONSTANT)
        new = (m == 0) & (den > 0)
        out[new] = num[new] / den[new][:, None]
        m[new] = 1.0
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# ── GLB ───────────────────────────────────────────────────────────────────────

def write_textured_glb(path: Path, mesh, uv: np.ndarray, tex: np.ndarray,
                       unit_scale: float, jpeg_quality: int) -> None:
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.triangles, dtype=np.int64)
    VN = np.asarray(mesh.vertex_normals, dtype=np.float64)
    corner_v = F.reshape(-1)
    corner_uv = uv.reshape(-1, 2)
    q = np.round(corner_uv * (1 << 20)).astype(np.int64)
    keys = np.column_stack([corner_v, q])
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    first = np.zeros(len(uniq), dtype=np.int64)
    first[inv[::-1]] = np.arange(len(inv))[::-1]
    pos = (V[corner_v[first]] * unit_scale).astype(np.float32)
    nrm = VN[corner_v[first]].astype(np.float32)
    tcs = corner_uv[first].astype(np.float32)
    idx = inv.astype(np.uint32)

    ok, jpg = cv2.imencode(".jpg", tex[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    jpg = jpg.tobytes()

    chunks, views_meta, off = [], [], 0

    def add(data: bytes, target=None) -> int:
        nonlocal off
        pad = (-off) % 4
        if pad:
            chunks.append(b"\x00" * pad)
            off += pad
        bv = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            bv["target"] = target
        views_meta.append(bv)
        chunks.append(data)
        off += len(data)
        return len(views_meta) - 1

    bv_pos = add(pos.tobytes(), 34962)
    bv_nrm = add(nrm.tobytes(), 34962)
    bv_uv = add(tcs.tobytes(), 34962)
    bv_idx = add(idx.tobytes(), 34963)
    bv_img = add(jpg)
    gltf = {
        "asset": {"version": "2.0", "generator": "fipmesh texture_mesh.py"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
            "indices": 3, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 1.0},
            "doubleSided": False}],
        "textures": [{"source": 0, "sampler": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"bufferView": bv_img, "mimeType": "image/jpeg"}],
        "accessors": [
            {"bufferView": bv_pos, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": pos.min(axis=0).tolist(), "max": pos.max(axis=0).tolist()},
            {"bufferView": bv_nrm, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": bv_uv, "componentType": 5126, "count": len(tcs), "type": "VEC2"},
            {"bufferView": bv_idx, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
        ],
        "bufferViews": views_meta,
        "buffers": [{"byteLength": off}],
    }
    body = b"".join(chunks)
    body += b"\x00" * ((-len(body)) % 4)
    gltf["buffers"][0]["byteLength"] = len(body)
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + 8 + len(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"glTF" + (2).to_bytes(4, "little") + total.to_bytes(4, "little"))
        fh.write(len(js).to_bytes(4, "little") + b"JSON" + js)
        fh.write(len(body).to_bytes(4, "little") + b"BIN\x00" + body)
    log(f"wrote {path} ({total / 1e6:.1f} MB: {len(F):,} faces, {tex.shape[0]} px texture)")


# ── main ──────────────────────────────────────────────────────────────────────

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", required=True, type=Path, help="Stage 4 mesh (PLY/OBJ, Stage 4's units and pose)")
    ap.add_argument("--pose", type=Path, default=None,
                    help="4x4 JSON: Stage 4 mesh frame from the merged/side-1 frame (default: identity)")
    ap.add_argument("--side", nargs="+", action="append", metavar=("WORKSPACE", "IMAGE_ROOT"), required=True,
                    help="COLMAP workspace, processed image root, and optionally a JSON 4x4 "
                         "taking this side into side 1's frame (Stage 3's *_transform.json). Repeatable.")
    ap.add_argument("--out", required=True, type=Path, help="output .glb")
    ap.add_argument("--faces", type=int, default=300000, help="decimate to this many faces (0 = keep)")
    ap.add_argument("--size", type=int, default=8192, help="texture width/height in pixels")
    ap.add_argument("--unit-scale", type=float, default=1.0, help="multiply positions on export (0.001: mm -> m)")
    ap.add_argument("--min-cos", type=float, default=0.2, help="ignore views more oblique than this")
    ap.add_argument("--smooth-iters", type=int, default=10)
    ap.add_argument("--keep-ratio", type=float, default=0.6,
                    help="switch a face to its neighbours' view if that scores at least this fraction of its best")
    ap.add_argument("--uv-partitions", type=int, default=16, help="UVAtlas parallel partitions")
    ap.add_argument("--jpeg-quality", type=int, default=92)
    ap.add_argument("--web-out", type=Path, default=None,
                    help="also write a small textured GLB for the website, re-baked from the photos")
    ap.add_argument("--web-faces", type=int, default=100000, help="faces in the website GLB")
    ap.add_argument("--web-size", type=int, default=4096, help="texture width/height of the website GLB")
    ap.add_argument("--web-jpeg-quality", type=int, default=85)
    ap.add_argument("--colmap", default="colmap")
    return ap.parse_args(argv)


WEB_FILE_LIMIT = 25 * 2**20      # Cloudflare's per-file limit for the website


def bake_variant(mesh, views: list[View], a, out: Path, size: int, jpeg_quality: int) -> int:
    """Unwrap, choose photos, bake and write one textured GLB. Returns its size in bytes."""
    uv = unwrap(mesh, size, a.uv_partitions)
    face_id, bary = rasterize(uv, size)
    label, score = select_views(mesh, views, a.min_cos, a.smooth_iters, a.keep_ratio)
    tex, done = bake(mesh, views, label, score, face_id, bary)
    del score
    fill_from_vertex_colors(mesh, face_id, bary, tex, done)
    tex = bleed(tex, done)
    write_textured_glb(out, mesh, uv, tex, a.unit_scale, jpeg_quality)
    return out.stat().st_size


def main(argv=None) -> int:
    a = parse_args(argv)
    pose = np.asarray(json.loads(a.pose.read_text()), dtype=np.float64) if a.pose else np.eye(4)
    views: list[View] = []
    for spec in a.side:
        if len(spec) not in (2, 3):
            raise SystemExit("--side takes WORKSPACE IMAGE_ROOT [TRANSFORM_JSON]")
        to_side1 = (np.asarray(json.loads(Path(spec[2]).read_text()), dtype=np.float64)
                    if len(spec) == 3 else np.eye(4))
        views += load_side_views(a.colmap, Path(spec[0]), Path(spec[1]), pose @ to_side1)
    if not views:
        log("no views found; nothing to texture")
        return 2
    mesh = prepare_mesh(a.mesh, a.faces)
    bake_variant(mesh, views, a, a.out, a.size, a.jpeg_quality)
    if a.web_out:
        log(f"website version: {a.web_faces:,} faces, {a.web_size} px")
        web = prepare_mesh(mesh, a.web_faces)        # decimation carries the vertex colours along
        nbytes = bake_variant(web, views, a, a.web_out, a.web_size, a.web_jpeg_quality)
        if nbytes > WEB_FILE_LIMIT:
            log(f"warning: {a.web_out.name} is {nbytes / 2**20:.1f} MiB, over the website's "
                f"{WEB_FILE_LIMIT / 2**20:.0f} MiB per-file limit; lower --web-size or --web-faces")
    log("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
