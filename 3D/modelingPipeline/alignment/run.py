"""
run.py -- headless CLI (no GUI). Aligns B onto A and writes a merged PLY.

  ./venv/bin/python run.py A.ply B.ply -o merged.ply [--method opening|fpfh|both]
                                                     [--voxel 0.5] [--view]
"""
import argparse
import json
import os
import align


SILHOUETTE_TOLERANCE = 0.02    # fraction of points; right poses measured 0-0.015, vetoed wrong ones 0.049+


def _centred(world, A, B):
    """A *_transform.json (world = to_a @ T @ from_b, see the end of main) back
    to T in the centred frames align.* works in."""
    import numpy as np
    to_a, from_b = np.eye(4), np.eye(4)
    to_a[:3, 3] = A.centroid
    from_b[:3, 3] = -B.centroid
    return np.linalg.inv(to_a) @ np.asarray(world, dtype=float) @ np.linalg.inv(from_b)


def _pose_gap(B, T1, T2):
    """Median distance (model units) side B's points end up apart under T1 vs T2."""
    import numpy as np
    P = np.asarray(B.pcd.points)
    return float(np.median(np.linalg.norm((P @ T1[:3, :3].T + T1[:3, 3]) - (P @ T2[:3, :3].T + T2[:3, 3]), axis=1)))


def choose(results, A, B, voxel=None, excluded=None, log=print):
    """Pick one pose from every candidate all methods refined.

    1. Silhouette veto: each side's photos saw the whole object against the
       black fill, so at the right pose every point of the other side,
       moved into this side's frame, projects inside the outline. Candidates
       that stick out more than SILHOUETTE_TOLERANCE beyond the best one are
       dropped. (On near-symmetric pieces geometry scores can't tell a wrong
       flip apart; this can. A box flipped the wrong way still fits its
       outlines, which is why it's a veto and not the whole rule.)
    2. Closedness gates out the open 'collapse' poses.
    3. Among what's left, the finest-scale overlap (detail_fit) decides, as
       each method's own chooser does.
    Colour agreement is logged for reference. With `excluded`, poses within 1%
    of the object's size of it are skipped (Stage 4's automatic retry).
    Checked against 18 replays of finished scans with known-good transforms
    (Statua, the case and the amethyst at several settings): 18/18."""
    import math
    import align
    voxel = voxel or min(A.extent, B.extent) * 0.01
    pool = [(r.method, c) for r in results.values() for c in r.refined]
    if excluded is not None:
        keep = [(m, c) for m, c in pool if _pose_gap(B, c.T, excluded) > 0.01 * B.extent]
        log(f"[choose] excluding the given pose: {len(pool) - len(keep)} of {len(pool)} candidates dropped")
        pool = keep or pool
    views_a = align.load_side_views(A.path) if not A.is_mesh else None
    views_b = align.load_side_views(B.path) if not B.is_mesh else None
    sil = {}
    for _, c in pool:
        c.colour_err, c.colour_pairs = align.colour_error(A, B, c.T, voxel)
        sil[id(c)] = align.silhouette_error(A, B, c.T, views_a, views_b)
    finite = [v for v in sil.values() if math.isfinite(v)]
    survivors = pool
    if finite:
        line = min(finite) + SILHOUETTE_TOLERANCE
        survivors = [(m, c) for m, c in pool if not math.isfinite(sil[id(c)]) or sil[id(c)] <= line] or pool
        log(f"[choose] silhouette veto: {len(pool) - len(survivors)} of {len(pool)} candidates stick out "
            f"of the photos' outlines")
    else:
        log("[choose] silhouette check skipped (no dense workspace next to the clouds)")
    cmax = max(c.closed for _, c in survivors)
    gate = max(0.6, cmax - 0.2)
    closed = [(m, c) for m, c in survivors if c.closed >= gate] or survivors
    ranked = sorted(closed, key=lambda mc: (round(mc[1].detail, 3), -mc[1].detail_rmse), reverse=True)
    log("[choose]   candidate              outside  closed  detail  colour_err (pairs)")
    for m, c in sorted(pool, key=lambda mc: -mc[1].detail):
        mark = "*" if c is ranked[0][1] else ("x" if all(c is not s for _, s in survivors) else " ")
        log(f"[choose] {mark} {c.name:22s} {sil[id(c)]:7.3f}  {c.closed:6.3f}  {c.detail:6.3f}  "
            f"{c.colour_err:6.3f} ({c.colour_pairs})")
    if len(ranked) > 1 and ranked[0][1].detail - ranked[1][1].detail < 0.02:
        log(f"[choose] close call: {ranked[0][1].name} vs {ranked[1][1].name} "
            f"(detail {ranked[0][1].detail:.3f} vs {ranked[1][1].detail:.3f})")
    m, c = ranked[0]
    return align.AlignResult(m, c.T, c.fit, c.rmse, closed=c.closed, detail=c.detail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("A", help="fixed / target PLY")
    ap.add_argument("B", help="moving / source PLY")
    ap.add_argument("-o", "--out", default="merged.ply")
    ap.add_argument("--method",
                    choices=["opening", "fpfh", "collapse", "all"], default="all")
    ap.add_argument("--voxel", type=float, default=None)
    ap.add_argument("--samples", type=int, default=60000)
    g = ap.add_argument_group("ICP refinement (coarse-to-fine, off by default)")
    g.add_argument("--refine", action="store_true",
                   help="polish the chosen pose with a multi-stage ICP on dense clouds")
    g.add_argument("--refine-thresholds", default="3,1,0.5,0.25",
                   help="comma list of correspondence distances, in voxels, one per stage")
    g.add_argument("--refine-iters", type=int, default=100, help="max ICP iterations per stage")
    g.add_argument("--refine-tol", type=float, default=1e-7, help="relative convergence tolerance")
    g.add_argument("--refine-points", type=int, default=300000, help="dense points per side")
    g.add_argument("--refine-band", type=float, default=0.0,
                   help="0=off; else keep only points within band*threshold of the other side")
    g.add_argument("--refine-robust", type=float, default=0.0,
                   help="0=off; else Tukey robust loss with this sigma (in voxels)")
    sg = ap.add_argument_group("Seam resolution (drop the less confident side where the halves disagree)")
    sg.add_argument("--resolve-seam", action="store_true",
                    help="needs COLMAP .vis + images.bin next to each fused.ply (auto-found)")
    sg.add_argument("--seam-tau", type=float, default=0.3,
                    help="gap in voxels beyond which overlapping points count as a conflict")
    sg.add_argument("--seam-window", type=float, default=10.0, help="local window size in voxels")
    sg.add_argument("--seam-min-count", type=int, default=20,
                    help="other side must have this many points nearby for a conflict")
    sg.add_argument("--seam-margin", type=float, default=0.0,
                    help="local-confidence lead required before dropping a point")
    sg.add_argument("--seam-passes", type=int, default=3, help="re-evaluate after dropping, up to N times")
    sg.add_argument("--seam-mode", choices=["patch", "point"], default="point",
                    help="patch: compare competing sheets' local mean confidence; "
                         "point: drop points below the other side's local mean")
    sg.add_argument("--seam-min-conf", type=float, default=0.35,
                    help="also drop any point below this confidence wherever the other side "
                         "covers the surface (0=off; median confidence is about 0.5)")
    sg.add_argument("--seam-floor-both", action="store_true",
                    help="apply --seam-min-conf to BOTH sides everywhere (old behaviour; can leave "
                         "holes). Default applies it only to the less confident side of each patch.")
    sg.add_argument("--seam-global-min-conf", type=float, default=0.0,
                    help="drop ANY point below this confidence, overlap or not (0=off)")
    sg.add_argument("--views-cap", type=int, default=8,
                    help="view count at which the view-count term of confidence saturates")
    g.add_argument("--report", default=None,
                   help="write ICP diagnostics JSON here (default: icp_report.json next to --out)")
    ap.add_argument("--init-transform", default=None,
                    help="JSON 4x4 B->A transform in the sides' own frames (as *_transform.json "
                         "writes): skip the method search and start from it (refine/seam still apply)")
    ap.add_argument("--exclude-transform", default=None,
                    help="JSON 4x4 B->A transform (a *_transform.json) to rule out: candidates "
                         "within about 1%% of the object's size of it are skipped (Stage 4's "
                         "automatic re-alignment uses this)")
    ap.add_argument("--view", action="store_true", help="open an Open3D window")
    args = ap.parse_args()

    A = align.load_mesh(args.A, n_sample=args.samples)
    B = align.load_mesh(args.B, n_sample=args.samples)

    import numpy as np
    if args.init_transform:
        # *_transform.json is world = to_a @ T @ from_b (see the end of main);
        # undo the centering to get T in the centred frames align.* works in.
        T0 = _centred(json.load(open(args.init_transform)), A, B)
        best = align.AlignResult("init", T0, float("nan"), float("nan"))
        print(f"\nStarting from {args.init_transform} (method search skipped)")
    else:
        fns = {"opening": align.align_opening, "fpfh": align.align_fpfh,
               "collapse": align.align_collapse}
        methods = list(fns) if args.method == "all" else [args.method]
        results = {}
        for m in methods:
            print(f"\n=== {m} ===")
            results[m] = fns[m](A, B, voxel=args.voxel)

        excluded = None
        if args.exclude_transform:
            excluded = _centred(json.load(open(args.exclude_transform)), A, B)
        best = choose(results, A, B, args.voxel, excluded)
        print(f"\nBest method: {best.method}  closed={best.closed:.3f}  "
              f"detail_fit={best.detail:.3f}  fit={best.fitness:.3f}  rmse={best.rmse:.4g}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    T = best.transform
    if args.refine:
        print("\n=== refine ===")
        voxel = args.voxel or min(A.extent, B.extent) * 0.01
        params = align.RefineParams(
            thresholds=align.RefineParams.parse_thresholds(args.refine_thresholds),
            max_iters=args.refine_iters, tol=args.refine_tol, points=args.refine_points,
            band=args.refine_band, robust=args.refine_robust)
        T, report = align.refine_icp(A, B, T, voxel, params)
        report["method"] = best.method
        report["selection"] = {"fitness": best.fitness, "rmse": best.rmse,
                               "closed": best.closed, "detail": best.detail}
        rp = args.report or os.path.join(os.path.dirname(os.path.abspath(args.out)),
                                         "icp_report.json")
        with open(rp, "w") as fh:
            json.dump(report, fh, indent=1)
        print(f"[icp] report -> {rp}")
    keepA = keepB = None
    if args.resolve_seam:
        import confidence
        print("\n=== resolve seam ===")
        cAll = confidence.confidence_for_cloud(args.A, args.views_cap)
        cBll = confidence.confidence_for_cloud(args.B, args.views_cap)
        if cAll is None or cBll is None or A.is_mesh or B.is_mesh or A.keep_idx is None or B.keep_idx is None:
            print("[seam] skipped: confidence data unavailable (need point-cloud PLYs with COLMAP .vis files)")
        else:
            cA, cB = cAll["conf"][A.keep_idx], cBll["conf"][B.keep_idx]
            voxel = args.voxel or min(A.extent, B.extent) * 0.01
            PA, PB = align.centered_points(A, B, T)
            keepA, keepB, srep = align.resolve_seam(
                PA, cA, PB, cB, voxel,
                align.SeamParams(
                    tau=args.seam_tau, window=args.seam_window, min_count=args.seam_min_count,
                    margin=args.seam_margin, passes=args.seam_passes,
                    min_conf=args.seam_min_conf, floor_loser_only=not args.seam_floor_both,
                    global_min_conf=args.seam_global_min_conf, mode=args.seam_mode))
            base = os.path.splitext(os.path.abspath(args.out))[0]
            with open(base + "_seam_report.json", "w") as fh:
                json.dump(srep, fh, indent=1)
            align.save_seam_audit(A, B, T, keepA, keepB, base + "_seam_audit.ply")
            print(f"[seam] audit cloud -> {base}_seam_audit.ply")
    align.save_merged(A, B, T, args.out, keepA, keepB)
    print(f"Saved merged -> {args.out}")
    # The side-B → side-A transform in the sides' own (uncentered) frames,
    # so later steps can move B's cameras too, not just its points.
    import numpy as np
    to_a, from_b = np.eye(4), np.eye(4)
    to_a[:3, 3] = A.centroid
    from_b[:3, 3] = -B.centroid
    world = to_a @ np.asarray(T) @ from_b
    tf_path = os.path.splitext(os.path.abspath(args.out))[0] + "_transform.json"
    with open(tf_path, "w") as fh:
        json.dump(world.tolist(), fh, indent=1)
    print(f"Saved B->A transform -> {tf_path}")

    if args.view:
        import open3d as o3d
        o3d.visualization.draw_geometries(
            align.view_geometries(A, B, T=T),
            window_name=f"{best.method}  green=A red=B")


if __name__ == "__main__":
    main()
