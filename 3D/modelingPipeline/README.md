# Modeling — Tablet Reconstruction

The reconstruction half of the `3D/` pipeline: from captured photos to a meshed
model, driven by a terminal UI (`app.py`, built with [Textual](https://textual.textualize.io/)).
It runs in any terminal: Windows Terminal (native or under WSL), a Linux
desktop, a Docker container, or over SSH. See the
[repo setup guide](../../SETUP.md) for first-time install.

## Prerequisites

On Windows, use the native install in
[`../WINDOWS_SETUP.md`](../WINDOWS_SETUP.md). On Linux, use Docker:
[`DOCKER.md`](DOCKER.md). Either one replaces this section, which is the manual
install for WSL2 or a Linux machine without Docker.

- **OS: WSL2 (Ubuntu)**, Python 3.9–3.12 (not 3.13/3.14 — open3d has no
  prebuilt wheels there yet).
- **CUDA-enabled COLMAP** — see the dependency notes below and
  [`BUILDING_COLMAP.md`](BUILDING_COLMAP.md).
- **exiftool**: `sudo apt install exiftool`.
- **cuDNN 9 for CUDA 12** (`cudnn9-cuda-12`) for `rembg[gpu]` — needs NVIDIA's
  CUDA repo + GPG key; see [`../README.md`](../README.md#setup) or
  [`../../SETUP.md`](../../SETUP.md).
- Python deps from `requirements.txt`.

## Setup

```bash
sudo apt install exiftool
python3 -m pip install --break-system-packages -r requirements.txt
```

`requirements.txt` pulls `open3d`, `pymeshlab` (watertight mesh repair),
`mapbox_earcut` (the flat back on single-side scans),
`numpy<2.5`, `rembg[gpu]` (use plain `rembg`
on a CPU-only machine) with `onnxruntime-gpu<1.27`, `pillow`,
`opencv-python-headless` (mask cleanup), `textual` (the terminal UI) and
`pytest` (tests). `torch` isn't needed (rembg 2.x runs its models through
onnxruntime); an existing install can stay or be removed with
`python3 -m pip uninstall torch`.
rembg downloads its `birefnet-general` model on first use. For the cuDNN runtime
that `onnxruntime-gpu` needs, and for raising WSL's RAM/swap limits if runs get
OOM-killed, see [`../README.md`](../README.md#setup).

## Dependencies

### COLMAP must have CUDA

`sudo apt install colmap` installs a **CPU-only** build with **no CUDA
support** — too slow for this pipeline. Build a CUDA-enabled COLMAP instead and
place it at `colmap_local` in this folder (or point `FIPMESH_COLMAP_BIN` at it).
Full instructions and a helper script: [`BUILDING_COLMAP.md`](BUILDING_COLMAP.md).

`run.sh` resolves the COLMAP binary in this order:

1. `$FIPMESH_COLMAP_BIN` if set (overrides everything).
2. `./colmap_local` if present and executable (auto-detected).
3. `colmap` on `PATH` otherwise.

### Checking what's installed

`run.sh` calls `src/check_config.sh` on startup, which reports which system and
Python deps are missing and (on Debian/Ubuntu) prints an `apt-get install`
suggestion. Run it to check your environment:

```bash
bash src/check_config.sh python3 colmap -- numpy open3d
```

(Arguments before `--` are system tools; after `--` are Python modules.)

## Usage

```bash
python3 app.py
```

(On native Windows: `venv\Scripts\python app.py`; see
[`../WINDOWS_SETUP.md`](../WINDOWS_SETUP.md). In Docker:
`docker compose run --rm pipeline` from this folder; see
[`DOCKER.md`](DOCKER.md).)

The left sidebar has one card per stage (blue = running, green = done, red =
failed) with **Run Stage** and **View …** buttons, plus **Run all** / **Stop**.
Settings are in tabs on the right; the output log is underneath. Mouse and
keyboard both work. Keys (also listed in the footer; ctrl+p opens the command
palette with the menu items):

| Key | Action |
| --- | --- |
| `r` (or `ctrl+r`) / `s` | Run all stages / stop the running stage (stops COLMAP and everything else it started). `r`, `s` and `q` are ignored while a settings field has focus; `ctrl+r` works anywhere |
| `o` | Open the session (output) folder in the file manager |
| `ctrl+s` | Save current settings as default (`app_defaults.json`) |
| `i` | Show ICP details (the last alignment's `icp_report.json`) |
| `l` | Maximise / restore the log; `ctrl+↑` / `ctrl+↓` resize it, or drag the bar above it |
| `t` | Cycle colour themes (Campbell, One Half Dark, ...) |
| `q` | Quit (asks first if a stage is running) |

The `…` buttons next to path fields open a folder/file browser: drives and
mounts on the left, recent folders, a folder tree, and a path box that also
takes Windows paths (`D:\scans`, `\\server\share`). Under WSL it opens the
Windows folder picker first (untick "Open Windows dialog first" to use the
in-terminal browser only). "New folder…" (Ctrl+N) makes a folder inside the one
in the path box; typing a folder that doesn't exist yet and pressing Select
offers to create it. Clicking a folder opens it; collapse it with its arrow or
Space. Windows paths typed straight into a path field are converted when you
leave the field.

The log height, theme, recent folders and that choice are kept in
`.tui_state.json` (not committed).

A run uses the settings as they were when it started; edits made while it
runs apply to the next run. Run and Save defaults refuse while a numeric
field holds something that isn't a number (it's shown in red). Quitting,
closing the terminal or losing the SSH connection stops any running stage,
including COLMAP.

### Running on Linux / over SSH

The app itself only needs a terminal, so it works over SSH or on a plain Linux
box. The Windows-only extras switch off automatically outside WSL. Only the
**View** buttons need a display:

- **View Photos** opens the processed-images folder: Explorer under WSL,
  `xdg-open` on a Linux desktop. Over SSH it shows the folder path instead.
- **View Cloud / Merged / Mesh** launch `viewer.py` (an Open3D window). Under
  WSL a native Windows Python with `open3d` installed is used if one is found,
  otherwise the WSL Python through WSLg. On Linux they need `DISPLAY` or
  `WAYLAND_DISPLAY`; over SSH they show the file path instead.

### Tests

```bash
python3 -m pytest tests
```

Tests cover the progress parsers, `app_defaults.json` load/save, the exact
command lines and env vars each stage builds, stopping, and the UI (run
headless). They don't need COLMAP, CUDA or a GPU.

## Pipeline stages

Mirrors the `app.py` module docstring:

1. **Background removal** — `process_photos.py`
2. **COLMAP MVS** — `run.sh` (once per side; `FIPMESH_SKIP_RECON=1` to reuse an
   existing reconstruction), which calls `src/main.sh` → `src/run_colmap_mvs.py`.
   With the Scale tab on, each side is scaled to millimeters right after
   `colmap mapper` (`scale/`; see [Absolute scale](#absolute-scale-reference-ring))
3. **FPFH alignment** — `alignment/run.py` → `output/aligned_cloud/merged_fpfh.ply`
4. **Mesh reconstruction** — `src/reconstruct_mesh.py` → `output/recon/` and
   `output/model.gltf` (plus `output/model_simplified.glb`; when Photo texture
   is on, the photo-textured `output/model_textured.glb` and its website-size
   `output/model_textured_simplified.glb`; and, if the Inputs tab's Artifact
   info Name is set, `output/info.txt`)

### Presets

`presets/low.json`, `medium.json` and `high.json` set only the speed/quality
trade-off (COLMAP Quality, Image stride and the Photo texture settings) and
leave everything else as it is. Load one from the command palette
(**Ctrl+P → "Load preset: low"**), then **Ctrl+S** if it should stay the
default. Each file's `_about` says what it is for.

| Preset | Quality | Geometric pass | Stride* | Photos per side* | Two-sided scan (RTX 5060 Ti) |
|---|---|---|---|---|---|
| low | `low` | off | 4 | ~100 | ~1-1.5 h (Stage 2 ~25-30 min) |
| medium | `medium` | off | 2 | ~200 | ~2-2.5 h (Stage 2 ~1.5-2 h) |
| high | `sharp` | on | 2 | ~200 | ~12-13 h |

`low` and `medium` skip PatchMatch's second (geometric-consistency) pass,
which made dense stereo about 2.4x faster with the mesh a median 0.04-0.06 mm
from the two-pass one on Statua, the case and the amethyst (slightly more fine
surface noise, not visible in the textured models).

\* Strides assume about 200 photos per camera per side; for a ~300-photo
capture use 6 / 3 / 3. With the photo texture, `low` keeps ink and surface
marks about as sharp as `sharp` did; what the slower presets add is geometry
(fine relief, deep recesses). On the test scans `low`'s mesh was within
0.25 mm of `medium`'s over 90-99% of the surface. `low` suits flat or gently
curved objects (tablets, books); for spiky or deeply recessed ones (crystal
clusters) use `medium`: on the amethyst `low` rounded the crystal points and
left flat patches where the two sides meet. Thin objects (a single palm leaf)
can fail at any preset: their two sides' clouds overlap.

### Run records

Every run started from the app (one stage or Run all) also writes to the
output folder:

- `pipeline.log`: every log line with a millisecond timestamp, including all
  subprocess output. Each run is appended under a `===== run started … =====`
  header.
- `pipeline_runs.json`: `{"runs": [...]}`, one entry per run with every
  setting, the machine and package versions (git commit, stage venv packages,
  GPU), input image counts and sizes, and for each stage its start/end,
  `duration_s`, result (`done`/`failed`/`stopped`), the time each progress step
  was reached, and output sizes (processed images, point counts). It is
  rewritten after each stage, so a crash keeps the stages that finished.
  With the Scale tab on, Stage 2's entry also keeps each side's scale result,
  including the ring radii in COLMAP's own units, so a scan can be rescaled
  exactly later if the ring is measured better.

## GUI reference

`app.py` has five settings tabs (Inputs, COLMAP, Reconstruct, Alignment, Scale)
plus the stage sidebar that walks the four stages in order and streams live
output to the log pane. Settings persist between runs in `app_defaults.json`
(delete it to reset to the values below). Where a field has a longer
explanation, the app shows it under the control (the longer ones fold away
under an "About: …" line). This section is a quicker reference, not a
replacement for those.

### Inputs tab

**Paths**
- **Input dir / Output dir** — source photo folder and where the pipeline
  writes everything. Output defaults to `<input>_recon` next to the input once
  you pick one.
- **Primary / Secondary** side folder names (default `side1`/`side2`) — the
  subfolder names under the input dir holding each side's photos. Leave
  Secondary blank to skip Stage 3 (alignment) and reconstruct a single side.
  Auto-detected from the input dir's structure when you pick or type it.

**Artifact info** (optional, not persisted in `app_defaults.json` — specific
to one artifact, unlike the rest of this tab) — **Name**, **Type**,
**Description**, **Link**, **Link Label**. If Name is set, Stage 4 writes an
`info.txt` next to `model.gltf`/`model_simplified.glb` in the website's
artifact-metadata format (see
[`../../website/artifacts/README.md`](../../website/artifacts/README.md)),
ready to drop straight into `website/artifacts/<id>/` (the full `model.gltf`
is usually far over the website's 25 MiB per-file limit: use
`model_simplified.glb` or compress it first, see
[`../../website/README.md`](../../website/README.md#file-size-limit-compress-models)). Link and Link Label are
each independently optional. Leave Name blank to skip writing it. Can also be
generated standalone, without the GUI: `python3 -m src.artifact_info
--output-dir ... --name ... --type ... --description ... [--link ...]
[--link-label ...]`.

**Background removal** (`process_photos.py`, Stage 1)
- **Background** — `white` / `black` / `transparent` composite color for the
  masked output. Transparent keeps a PNG alpha channel; white/black composite
  the tablet onto a solid backdrop.
- **Hard mask cutoff** (default **on**) — thresholds rembg's soft alpha matte
  to a binary mask instead of leaving a blended gradient at the silhouette.
  Recommended on; see the in-app note for why (CLI: `--hard-mask` /
  `--no-hard-mask`).
- **Black / White / Value threshold** (0 = off) — force near-black, near-white,
  or near-black-*or*-white background pixels transparent by raw channel/value
  cutoff, on top of rembg's mask.
- **Chroma threshold** (0 = off, try 15–30) — removes low-saturation colour
  bleed left around the mask edge; only safe against a neutral (black/white/
  grey) backdrop.
- **Edge band (px)** (0 = whole mask) — restricts the threshold cleanups above
  to a band this many pixels wide around the mask boundary, instead of the
  entire image.
- **Erode mask (px)** (0 = off) — shrinks the alpha mask inward by this many
  pixels after cleanup, matching what `erode_masks.py <folder> <px>` does to
  an already-processed folder.
- **Grow by colour** (0 = off, try 40–60) — grows the mask onto any
  colour-bearing region touching the tablet, regardless of hue. Fixes rembg
  dropping an attached, differently-coloured piece (e.g. a mounting board) as
  background. Only works against a neutral backdrop.
- **Convex-hull fill grown region** (default off) — bridges low-colour detail
  (e.g. a printed label) sitting on the grown region, even where it touches the
  region's own edge. Assumes the attached piece is roughly convex; off by
  default since most tablets aren't board-backed.
- **Passes** (1 = off) — re-runs background removal on its own output this many
  times; can clean up residual background at the cost of speed.
- **Seg. quality** (10–100%) — downscales the image fed to the segmentation
  model to save CPU/RAM time. Saved output is always full resolution; rembg
  resizes every model's input to a fixed size regardless, so this doesn't
  affect GPU VRAM.
- **rembg model** — which rembg/BiRefNet model performs the segmentation
  (default `birefnet-general`). Swap to a specialized model (e.g.
  `isnet-general-use`) if the default mis-segments a particular material.

**Experimental: COLMAP-side masking** — `process_photos.py --save-masks`
writes each photo's final binary mask as its own PNG (default `--mask-dir
<output>_masks`). If Stage 2 finds a matching `<processed-dir>_masks` folder
it passes it to `run.sh -m` automatically (per side: `-m <processed-dir>_masks/<side>`,
since each side runs through `run.sh` on its own), which feeds
`run_colmap_mvs.py --mask-path` so `feature_extractor`
and `stereo_fusion` ignore background pixels directly, instead of COLMAP
guessing from RGB alone. No GUI toggle for this — it's CLI/env-only
(`--save-masks`) and off by default, because it was found to be able to
destabilize camera pose estimation on low-texture images. **Prune fill
colour** below is the preferred, lower-risk fix for background bleed; masking
is left in for further experimentation.

### COLMAP tab

Mirrors `run_colmap_mvs.py`'s CLI/env options; see that script's `--help` for
full detail on any field.

- **Quality** — `extreme`/`high`/`medium`/`low` preset controlling COLMAP's
  internal image-size and matching trade-offs (higher = slower, more detail).
  `sharp` runs dense stereo on the full-size photos with medium's matching, and
  fuses the depth maps at about half size with tighter tolerances: on a 4032 px
  scan its fused cloud kept 1.7x medium's fine relief and 1.6x its coarse relief
  (checked against two independent photo sets), at roughly 3-4x medium's
  dense-stereo time (~5 h per 200-photo side on an RTX 5060 Ti). Fusion shrinks
  further by itself if the depth maps wouldn't fit the fusion cache.
- **Use GPU** / **GPU index** — enable CUDA dense matching/fusion and pick
  which GPU (`-1` = auto-select).
- **Image scale (0–1)** — downscale images before feature extraction.
- **Dense stereo** — **Geometric-consistency pass** (default on): PatchMatch
  computes each depth map twice, the second time for agreement with the
  neighbouring views; off skips that pass (about 2.4x faster dense stereo, see
  Presets) and fuses the first-pass maps. **Max source images per view**
  (0 = COLMAP's 20): fewer is faster, but 10 only saved ~18% on the test scans.
- **Image stride** — despite living on this tab, this drives Stage 1's own
  frame-skipping (`process_photos.py --stride N`, keep every Nth photo) so
  that COLMAP only ever receives the already-filtered images; COLMAP itself
  always runs with stride 1 against whatever Stage 1 produced.
- **SIFT**: **Max features**, **Peak threshold**, **Edge threshold** control
  how many/how strong the keypoints extracted per image are. **Domain size
  pooling** and **Estimate affine shape** are SIFT variants that trade extra
  compute for features more robust to scale/viewpoint change — useful for
  textureless or highly curved surfaces.
- **Matching**: **Guided matching** re-matches using estimated geometry for
  higher precision; **Max matches** caps matches kept per image pair.
- **Dense fusion → Fill mask erode (px)** (default 6, 0 = off) — fusion skips
  Stage 1's background fill (Background black or white), shrunk inward by this
  many pixels. PatchMatch's window straddles the tablet's outline, so depths
  spill a few pixels onto the fill; fused, they become points colored by a
  blend of tablet and fill — dark specks over the whole surface, since every
  part of the tablet is on the outline in some view. Masks are written to
  `dense/fill_masks/` and combined with Stage 1's own masks when those exist.
- **Threads / Cache** (0 = auto) — per-stage CPU thread counts and PatchMatch/
  fusion GPU cache sizes in GB; raise the caches if you have GPU memory to
  spare and are fusing large scenes, lower them if COLMAP runs out of VRAM.
- **Camera intrinsics** — **Share between sides** (default on): side 1's
  refined calibration (focal length + lens distortion, per camera folder) is
  saved to `<output>/camera_intrinsics.json`, and side 2 reuses it **fixed**
  (COLMAP's mapper is told not to refine focal length, distortion or principal
  point) instead of re-estimating its own. Independently estimated calibrations
  of the same lens differ by about 1% in focal length and a few % in distortion
  from side to side, which appears as the two surfaces not quite agreeing.
  Cameras are matched by folder name (`cam1` ↔ `cam1`); a camera missing from
  the file, or with different image dimensions, is estimated as usual (with a
  warning). Untick if the sides used different lenses. **Camera model** picks
  COLMAP's ImageReader model (default: COLMAP's own, currently SIMPLE_RADIAL).
  **Intrinsics file** optionally uses a `camera_intrinsics.json` from elsewhere
  (e.g. a separate calibration) for both sides, fixed. CLI: `--intrinsics-out`,
  `--intrinsics-in`, and `--share-intrinsics 1` for dual `--images-secondary`
  runs (which then run primary-then-secondary instead of in parallel). File
  format: `{"cameras": {"cam1": {"model": "SIMPLE_RADIAL", "width": 4032,
  "height": 3024, "params": [f, cx, cy, k]}}}`.
- **Secondary camera** — how side 2's reconstruction is re-posed relative to
  side 1 before alignment: **Rotate degrees/axis** plus **Extra rotate X/Y/Z**
  and **Translate X/Y/Z** for fine adjustment, and **Align mode**
  (`auto`/`manual`) for whether the pipeline estimates this automatically or
  uses only the values you entered.

### Reconstruct tab

Mirrors `src/reconstruct_mesh.py`'s CLI options (`python3 src/reconstruct_mesh.py
--help` for the authoritative descriptions and defaults).

- **Prune fill colour** — runs first, before any other cleanup. Drops fused
  points whose colour sits within a threshold of a flat background fill
  (`white`/`black`, matching Stage 1's **Background** setting; `none` for
  `transparent`, which has no single fill colour to prune by). Not a GUI
  field itself — the app derives it automatically from the Inputs tab's
  **Background** choice on every Stage 4 run (`reconstruct_mesh.py
  --prune-fill-color`/`--prune-fill-threshold`, default threshold 16). Targets
  background bleed that triangulated as fake surface; since it only ever
  deletes points from the already-fused cloud, it can't affect pose
  estimation the way COLMAP-side masking (above) can.
- **Point cloud filtering** — **Max input points** randomly downsamples before
  reconstruction (0 disables). **Outlier neighbors/std ratio** and **Radius
  outlier NB pts/factor** are Open3D's statistical and radius outlier removal
  passes (≤0 disables each).
- **DBSCAN clustering** — clusters the cleaned cloud and keeps only the
  largest, connected cluster(s), to drop disconnected background debris that
  outlier removal alone doesn't catch. **Eps factor** sets the neighbor-distance
  radius (as a multiple of median NN spacing) that defines a cluster; **min
  points** is the DBSCAN density threshold; **keep largest** caps how many
  clusters survive; **min cluster ratio** drops clusters smaller than this
  fraction of the largest one. **Max points** skips DBSCAN entirely above that
  cloud size (it's the slowest cleanup step).
- **Normals** — **max NN**/**orient K** control how many neighbors are used to
  estimate and consistently orient surface normals before Poisson.
- **Poisson engine** (default **meshlab**; `--poisson-engine` on the CLI) —
  `meshlab` runs pymeshlab's screened Poisson, whose surface is closed and
  2-manifold as reconstructed. It is kept untrimmed and uncropped, and
  decimation for the decimated and simplified exports preserves topology (each
  kept vertex takes the average color of the vertices it replaces, so stray
  dark points don't become dark spots), so
  every exported mesh is watertight with no hole patching (the log prints a
  `closed <mesh>: yes` line per mesh). Density trim, crop scale, linear fit and
  hole reduction below apply only to `open3d`, the older engine: Open3D's
  Poisson leaves non-manifold edges where surface sheets touch, cleanup turns
  them into holes, and the watertight repair then patches them, which showed
  up as flat spots and spikes on scans.
- **Poisson reconstruction** — **depth** is the octree resolution (higher =
  more detail, more memory); **linear fit** trades a bit of smoothness for
  sharper detail; **density trim quantile** strips the lowest-confidence
  Poisson surface (raise to trim more); **crop scale** bounds the output mesh
  to the point cloud's bounding box scaled by this factor, to cut Poisson's
  characteristic ghost geometry outside the actual scan.
- **Hole reduction** (checkbox) — a preset that loosens density trim, widens
  crop scale, and raises normal max NN together, so sparsely sampled areas
  (turntable rotation-axis poles, smooth/textureless surfaces) survive trimming
  instead of becoming holes. Overrides the three fields above when enabled;
  the watertight repair below closes whatever gaps remain.
- **Make mesh watertight** (checkbox, default **on**; `--watertight 0/1` on the
  CLI) — runs only on a mesh that isn't already closed, so in practice only
  with the `open3d` engine. Closes every hole left after cleanup and makes the triangle winding
  consistent, so the full, decimated and simplified meshes all come out as
  closed surfaces (3D-printable, valid volume, no see-through gaps). Density
  trimming cuts slits into smooth, sparsely sampled surfaces, and decimation and
  non-manifold cleanup can open more, so it runs on each exported mesh. Each
  hole is closed with MeshLab's hole filler (via `pymeshlab`); small
  non-orientable tangles from Poisson noise are cut out and re-closed; then only
  the patch triangles are subdivided to the surrounding edge length and only the
  new patch vertices are smoothed, so patches blend in. Original vertices never
  move, and patch vertices take the colour of the nearest original vertex. The
  log prints one `watertight <mesh>: yes (...)` line per mesh. This replaces the
  old Open3D boundary-triangulation hole filling and its size ratio / passes /
  smoothing options, which left holes behind (size cap, non-convergence, and
  decimation reopening them).
- **Single-side scans: close the back flat** (checkbox, default **on**;
  `--flat-back 1` on the CLI, passed only when there is no side 2). With one
  side scanned, Poisson closes the surface by inventing a smooth hull over
  everything the cameras never saw, which covers the real detail like a
  blanket. With this on, Stage 4 always uses the MeshLab engine, keeps only
  the faces within a few point spacings of the cloud, slices that surface with
  a plane fitted to its rim (placed just inside the rim's shallowest point, so
  the cut crosses real surface all the way round; expect it to take roughly
  10% of the scanned area off the ragged edge), and caps the clean planar
  cross-section with a flat grey back. The scanned side is never merged or
  smoothed, so it stays exactly as reconstructed, and the result is closed and
  consistently wound. Density trim, mesh cleanup, the watertight repair and
  smoothing are skipped for that mesh; decimation keeps the topology. If the
  surface can't be capped cleanly the log says so and Stage 4 carries on with
  the normal closed surface. `--flat-back-support-k` and
  `--flat-back-margin-k` tune the support distance and cut margin (in point
  spacings).
- **Mesh cleanup** — **Component min ratio/min triangles** drop small
  disconnected mesh pieces (by relative size and by absolute triangle count);
  **Component max count** caps how many components survive; **Smooth
  iterations** is post-cleanup Taubin smoothing; **Decimate target tris**
  is the quadric-decimation triangle budget for the main output mesh (≤0
  disables).
- **Simplified export** — always also writes `<name>_simplified.glb`: a single
  small vertex-colored binary glTF decimated to roughly **Simplified target
  verts**, meant for dropping straight into a web viewer. Set to 0 to disable.
- **Photo texture** (checkbox, default on) — after the mesh is written,
  `src/texture_mesh.py` decimates it to **Textured mesh faces** (default
  300,000), unwraps it and bakes the full-size processed photos into a
  **Texture size** square image (default 8192 px), written as
  `model_textured.glb` (about 15-25 MB). Each face takes the photo that sees it
  most densely; along the seams between photos the two fade into each other
  over one face, and the photos' black background fill is never sampled.
  Cameras come from each side's COLMAP model (side 2 via Stage 3's transform),
  so surface marks such as ink stay as sharp as the photos whatever the COLMAP
  quality: `low` at about 100 photos per side gave ink about as legible as
  `sharp` on a test manuscript, in about a quarter of medium's Stage 2 time.
  Faces no photo sees (a flat back cap, deep recesses) keep their vertex
  colour. A failure here only logs a warning. Adds 3-7 minutes.
  **Website version faces** / **Website texture size** (defaults 100,000 and
  4096 px; faces 0 = off) — the same bake again on a smaller mesh, written as
  `model_textured_simplified.glb` (about 5-8 MB) for the website: copy it into
  `website/artifacts/<id>/` with `info.txt` **instead of** `model_simplified.glb`
  (a folder with two `.glb` files is read as a two-sided pair).
- **Pose normalization** (checkbox, default off) — recenters the mesh at the
  origin and rotates it (via PCA on the vertices) so its widest cross-section
  lies in the XY plane and its thinnest axis (tablet thickness) lies along Z —
  like a coin lying flat. Applied once, before decimation, so every exported
  variant shares the same pose.

### Alignment tab

Stage 3 tries several candidate poses for side 2 (opening, FPFH, collapse) and
picks one. Candidates whose points stick out of the other side's photo outlines
(each side's `dense/images` against the black fill) more than 2% beyond the
best are vetoed first: near-symmetric pieces (the amethyst slab) otherwise let
a wrongly flipped or partly stacked pose win on fine-detail fit. Among the rest
the most closed shape with the best fine-detail fit wins. The log's
`[choose]` table lists every candidate's scores.

**Re-align automatically if the mesh looks misaligned** (default on): after
Stage 4, if over 35% of a two-sided mesh is hole-fill patches (good scans
measured 0.4-19%, misaligned merges 59-72%; Stage 4 writes the number to
`recon/recon_mesh_recon_qc.json`), Stage 3 runs again with that pose excluded,
the mesh is rebuilt, and the better attempt is kept (the first stays as
`*_attempt1`).

Controls `alignment/run.py`, Stage 3 (only runs when a Secondary side folder is
set on the Inputs tab).

- **Method** — `opening`/`fpfh`/`collapse`/`all`; `fpfh` (default) is FPFH
  feature matching + RANSAC, refined with ICP.
- **Voxel (0=auto)** — downsample voxel size used during alignment; 0 picks one
  from the cloud scale automatically.
- **Sample points** — how many points are sampled from each side's cloud for
  feature matching.
- **ICP refinement** (checkbox, default off; `--refine` on the CLI,
  off by default there) — after the pose is chosen, polishes it with a
  coarse-to-fine point-to-plane ICP on **dense** clouds. **Stage dists** are the
  correspondence distances in voxels, one per stage (default `3,1,0.5,0.25`);
  **Iters / stage** caps each stage (a stage stops early once converged);
  **Dense points** is the per-side sample used here, separate from **Sample
  points**; **Tolerance** is the relative convergence threshold; **Seam band**
  (>0) restricts each stage to points within band × distance of the other side;
  **Robust σ** (>0) uses a Tukey loss in voxels. Every run writes
  `aligned_cloud/icp_report.json`, and **Show ICP details…** plots it: before/
  after fitness and residuals, per-stage RMSE convergence, and a residual
  histogram. If RMSE plateaus while the seam still looks doubled, the leftover
  error is non-rigid and more ICP won't fix it. CLI: `python3 alignment/run.py
  A.ply B.ply -o out.ply --refine [--refine-thresholds ... --report ...]`.
- **Seam resolution** (checkbox, default **on** in the GUI; `--resolve-seam` on the CLI) —
  where both sides cover a surface but appear as separate sheets, drops the
  points of the less confident side. Confidence per point is COLMAP's view count
  (from each side's `dense/fused_component_00.ply.vis`) times how head-on the
  views were (camera poses from `dense/component_00/sparse/images.bin`). Points
  are only dropped, never moved, and only where the other side has >= **Min.
  other pts** nearby. **Mode** `point` drops any conflicting point below the
  other side's local mean confidence (stronger); `patch` compares whole
  competing sheets (gentler). Defaults: mode `point`, conflict gap 0.3 vox,
  confidence floor 0.35 (applied only to the less confident side of each patch,
  so coverage is kept), window 10, min other points 20, 3 passes. Density trim
  0.003 with the hole-reduction preset pairs well with it; higher trims leave
  holes where points were dropped. Outputs `merged_fpfh_seam_audit.ply` (dropped points black/orange) and
  `merged_fpfh_seam_report.json`. Needs point-cloud inputs with the `.vis`
  files present; otherwise it is skipped with a message.
- **PLY overrides** — point the alignment step at specific PLY files instead of
  the pipeline's own Stage 2 outputs, for re-running alignment in isolation
  (e.g. after manually editing a cloud). Leave blank to use the normal
  pipeline outputs.

### Scale tab

- **Scale to millimeters with the reference ring** (default on; scans without the ring just stay unscaled, with a warning) — see
  [Absolute scale](#absolute-scale-reference-ring) below.
- **Inner / Outer diameter (mm)** — the ring's size; defaults 200 / 216 (the
  design). Enter measured values if you have them.
- **Band width (mm)** (0 = not measured) — a caliper measurement of
  the band, (outer − inner) / 2. Only checks the fit; it doesn't set the scale.

## Absolute scale (reference ring)

COLMAP reconstructs each side at its own arbitrary scale, and Stage 3's
alignment is rigid, so it can't fix a size difference between the sides. A
ring of known size fixed to the turntable fixes both: Stage 2 finds the ring
in each side's **raw** photos and scales that side to millimeters before the
dense steps. The final `model.gltf` / `model_simplified.glb` are then in
meters (the glTF unit) and OBJ/PLY in millimeters.

**The ring.** 200 mm inner / 216 mm outer diameter, 1 mm tall. Print it black
and switch to white filament for the top 2–3 layers, so only the top face is
white: white side walls show up as a second outline about 1 mm lower and bias
the fit by around 1%. Fix it to the turntable (it turns with the tablet),
roughly centered, on the black felt. The tablet must sit inside it. It doesn't
need to be fully in frame; frame the tablet as usual.

**How it works** (`scale/ring.py`). The turntable axis comes from the camera
positions COLMAP solved (each camera circles it). A coarse search finds the
bright band in a few downscaled photos, then the ring's inner and outer edges
are found to sub-pixel accuracy in the full-size photos (skipping the tablet,
using Stage 1's mask) and one 3D circle (center, tilt, both radii) is fitted
to all of them at once. mm per model unit = the centerline radius in mm / the
fitted centerline radius. On synthetic scans it recovers the scale to within
about 0.02%; in practice the ring's measured size limits the accuracy.

**When it doesn't scale.** The run never fails because of the ring; the side
just stays unscaled with a warning in the log. A side is left unscaled if
the ring isn't found, the inner and outer edges disagree by over 1%, the
cameras disagree by over 1%, the band width is more than 25% off, or the
uncertainty is over 0.5%. If COLMAP split a side into several models, every
model must fit the ring or none is scaled. If one side scales and the other
doesn't, the scaled side is reverted so both still match. A ring more than
10 mm off the axis or tilted more than 3° only warns. The Stage 2 card shows
`scaled (mm)` or `unscaled (see log)`, and also warns whenever COLMAP splits
a side into several models (whether or not scaling is on).

**Outputs.**
- `colmap_<side>/scale.json`: status, mm per model unit, uncertainty, the
  ring in the scaled frame, and per model the full fit (raw radii, per-camera
  scales, edge counts, warnings).
- `colmap_<side>/scale/debug/`: photos with the fitted ring drawn on (green
  inner, red outer) and the edges used (yellow). Check these on a first run.
- `colmap_<side>/sparse_unscaled/`: the sparse models before scaling.
- `scale.json` in the session folder: the units of `model.gltf` and each
  side's result.

Stage 4 also removes any points on the ring or on the turntable outside it
(in case background removal kept the ring), and logs the mesh size in mm.

**Testing the ring on an existing scan**, without rerunning COLMAP:

```bash
python3 -m scale.apply fit --workspace <session>/colmap_side1 --raw <scan>/side1 \
    --processed <session>/processed/side1 [--inner-mm 200 --outer-mm 216]
```

It prints the scale and writes `colmap_side1/scale/fit_report.json` and the
debug photos; nothing else changes. `python3 -m scale.apply unscale
<workspace>` undoes a side's scaling.

**Scaling a scan that already ran with the Scale tab off**, without rerunning
COLMAP:

```bash
python3 -m scale.apply session --session <session> --scan <scan> [--fit-only]
```

It fits the ring on every side and, only if all sides fit, rescales each
side's sparse model, `fused.ply`, dense sparse model (including COLMAP 4.x's
`frames.bin` and `rigs.bin`, where the poses live), depth maps and
`camera_centers.json` to millimeters, so fusion can still be re-run on the
workspace afterwards. `--fit-only` reports without changing
anything. Then turn on the Scale tab and press Run Stage on Stages 3 and 4.
A side COLMAP split into several models can't be scaled this way.

## Structure

```
app.py                  Starts the terminal UI (4 stages)
app_defaults.json       Saved default settings, pre-filled when the app opens
pipeline/               UI-free core: settings registry, stage runner, parsers, paths, WSL helpers,
                        run records (runlog.py)
tui/                    Textual UI: layout, widgets, pickers, ICP details
tests/                  pytest suite (python3 -m pytest tests)
process_photos.py       Stage 1: background removal
erode_masks.py          Re-erode already-generated masks without rerunning Stage 1
run.sh                  Stage 2 orchestrator (COLMAP; resolves colmap binary)
src/check_config.sh     Dependency checker (invoked by run.sh)
src/main.sh             COLMAP MVS + meshing driver
src/run_colmap_mvs.py   COLMAP MVS stage
src/reconstruct_mesh.py Open3D Poisson meshing stage
src/artifact_info.py    Writes info.txt (website artifact metadata); also runnable standalone
alignment/              FPFH point-cloud alignment (align.py, run.py)
scale/                  Absolute scale from the reference ring (ring.py fit, apply.py Stage 2 hook)
viewer.py               Local model viewer
requirements.txt        Python dependencies
build_colmap.sh         Helper to build CUDA COLMAP into ./colmap_local
BUILDING_COLMAP.md      How to build CUDA-enabled COLMAP
```
