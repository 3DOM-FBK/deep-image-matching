# Implementation plans

Detailed approach for each roadmap step, written so that a Claude agent (or a developer) can
pick one up and continue. The short status view is in [roadmap.md](roadmap.md).

**Rules for whoever works on a step**
- One branch and one PR per step, from `master`, named as in the step title.
- Read the step before starting; if the code disagrees with it, fix the plan in the same PR.
- When done: mark the step ✅ with the PR number in `roadmap.md`, keep a few lines here on
  what was actually done (merged steps stay as a record), and list user-facing changes in
  the PR description.
- Do not widen the scope of a step; put new ideas in the backlog of `roadmap.md`.

### 0 — `chore/modernize-environment` ✅ (PR #121, merged 2026-12-14 as `1337af2`)
- **Fixes:** preselection tiling for RoMa, LoFTR, SE2-LoFTR, SRIF (typo, missing models for
  `PRESELECTION_AFFINE_TRANSFORM`, debug plot); verification threshold never below 1 in
  tiled detector-free matching.
- **Environment:** `requires-python>=3.11` (tested 3.11–3.13), `pycolmap>=4.2`, extras
  `degensac` and `se2loftr`, `opencv-contrib`/`pytorch_lightning`/`joblib` dropped, `dev`
  group, version only in `pyproject.toml`, markers `gpu` and `assets`, CI on 3.11/3.13.
- **Verification:** MAGSAC (OpenCV) is the default wherever the code picks one, and the shipped
  `config/*.yaml` files and docs use it too; pydegensac and the other OpenCV methods stay as options.
- **Docker:** environment-only image, compose services `dim` (CPU) and `dim-gpu`; GPU suite runs on the workstation.
- **Also:** `master` 2.1.0 merged (`superpoint+lightglue_pair`, `--gpu`, new scripts); ruff
  target `py311` with formatter and safe autofixes; README modernized.
- **Merged with:** CI green on Ubuntu, Windows and macOS (macOS 3.11 passed on an earlier
  run; the last one was cancelled by GitHub runner capacity). Not run since the `master`
  merge: the GPU suite on the workstation (do it before starting phase 1).

### 1 — `chore/torch-upgrade`
- **Upgrade:** torch 2.7 → current and torchvision (Python 3.14 wheels; PyPI wheels move from
  CUDA 12 to CUDA 13, which needs a recent driver); kornia to the matching release.
- **Cleanup in the same files:** `torch.cuda.amp` → `torch.amp`; torchvision
  `pretrained=True` → `weights=`; `torch.load` without `weights_only` (3 own, 25 vendored;
  check every checkpoint); NumPy alias types in vendored code; kornia 0.7.1 branches
  (`utils/tiling.py`, `tests/test_tiling.py`).
- **Dependencies:** rasterio → OpenCV in `matcher_base.py` and `extractor_base.py`; remove the
  scikit-image fallback in `estimate_affine_from_matches`.
- **Deprecations** (`DeprecationWarning`, still working; README already updated): LoFTR,
  ORB, KeyNet+AffNet+HardNet, `superpoint_open`; remove the unused `alike`. SuperGlue is
  removed in step W (licence), not deprecated; SRIF, RIPE and LiftFeat stay supported
  extractor.
- **Acceptance:** every pipeline loads its weights and runs on GPU; results equal to `master`.

### 2 — `refactor/pycolmap-storage`
- `utils/database.py` (372 lines) → `pycolmap.Database`; the `NO_PYCOLMAP` code goes away.
- **h5:** prototype writing keypoints, matches and two-view geometries directly to the
  pycolmap database during matching, replacing `io/h5_to_db.py` (453 lines). Measure first:
  write and random-access speed for large match sets, merging tile matches, resuming
  interrupted runs, disk usage. If h5 cannot go entirely, it stays as an optional export.
- **Verification:** pycolmap two-view geometry as an option next to MAGSAC; compare inliers,
  registered images and time on planar scenes (`example_thermal`, `example_cyprus`) before
  any change of default.
- **Acceptance:** equivalent keypoints/matches in the database; time and disk vs `master`.

### 3 — `feature/lowres-matching`
Today low-resolution SuperPoint+LightGlue runs twice with different settings (pair
generation and `tile_selection`, which re-reads and re-extracts each image for every pair).
A prototype is in `git stash` (find it with `git stash list | grep lowres-cache`): on
`example_temple_baal` (CPU) 24.8 s → 11.2 s, because tile selection went from 65% of the
run to ~1%.

1. **Cache** in `<output>/lowres/`: per-image features, per-pair matches (and affines,
   covisibility when available); each image processed once, each pair matched once;
   keypoints in original coordinates; invalidated when the backend or preset changes.
2. **One API** for pair selection, tile preselection and the coarse reconstruction:
   `match(img0, img1)` → points (+ optional affines, covisibility, relative rotation).
3. **Backend:** `superpoint+lightglue`, with the 4-rotation search already in
   `superpoint+lightglue_pair` (from `master`) as an option. Other backends come in step 6.
4. **Config:** one key, `general.lowres_matcher` (`none`, a backend or `auto`); resolution
   and thresholds are presets per backend. `tile_preselection_size` and
   `preselection_pipeline` are deprecated (mapped with a warning).
5. **Tests:** cache reuse, coordinates in the original frame, rotated images.

### 4 — `refactor/pycolmap-reconstruction`
| Removed | Lines | Replaced by |
|---|---|---|
| `io/colmap_read_write_model.py` | 584 | `pycolmap.Reconstruction` |
| `triangulation.py` helpers | 305 | `pycolmap.triangulate_points` |
| `reconstruction.py` | 110 | thin wrapper over `incremental_mapping` / `global_mapping` |

- Cameras (`cameras.yaml`, EXIF, single/multi camera) via `Camera`, `Rig`, `Frame`.
- **Exports** (Metashape/Bundler, MicMac, openMVG) read from the database and `Reconstruction`.
- **Scripts from `master`** (`export_to_bundler.py`, `triangulation_from_known_poses.py`,
  evaluation, historical) ported to the pycolmap 4.x API.
- **Acceptance:** equivalent models on the example datasets.

### 5 — `refactor/tiler`
Problems in `utils/tiling.py`: `compute_tiles_by_grid` and `compute_tiles_auto` raise
`NotImplementedError`; `TileSelection.GRID` pairs equal indices; the overlap type check
tests `window_size` instead of `overlap`; padding ignores the stride (last row/column may
be uncovered, to confirm); the whole image and all tiles are copied (numpy → torch →
numpy). Plan: a `TileGrid` dataclass computed from the image shape (lazy crops), modes
`by_size`, `by_grid`, `auto`; autotiling (`tile_size: auto`) from image size after `quality`,
the matcher's input size or keypoint budget, and free GPU memory; overlap as a fraction;
the chosen grid logged. Tests: coverage, odd sizes, small images, grey/RGB/RGBA.

### 6 — `feature/matchers-2026`
Each model is added once and registered both as a full-resolution matcher (with tiling) and
as a step-3 low-res backend:
- **LoMa** (B, L, G, R): `loma-r` is rotation invariant (UAV, aerial); `affine-loma` gives a
  local 2×2 affine per match, used directly by guided matching (step 8).
- **FlexGlue:** covisibility score, point transfer; check the DINOv3 weight licence and CPU
  speed; switch to pycolmap's implementation once released.
- **RoMa v2**, and finish `sift+lightglue`; a pycolmap SIFT extractor already exists in the
  deleted `dev_francesco` branch: `git show archive/dev_francesco:src/deep_image_matching/extractors/sift_pycolmap.py`.
- **Benchmark** of the low-res backends on the example datasets + Belvedere pair + a UAV
  block: time, inliers at 0/90/180°, pair-selection precision/recall; this sets the default
  `lowres_matcher` and lifts the `--upright` + `matching_lowres` restriction for
  rotation-invariant backends.

### 7 — `feature/coarse-reconstruction`
1. Coarse matching through the step-3 low-res matcher (same cache as pair selection and
   tiling); default backend = the fastest that registers all images.
2. Pairs: exhaustive for small sets; retrieval, sequential or GPS for large ones.
3. Verification, then `global_mapping`, with `incremental_mapping` as fallback (error, no
   model, disconnected models, or too few registered images, e.g. <90%); pose priors from
   GPS/EXIF; the log says which mapper produced the model.
4. Output in `<output>/coarse/`: poses, intrinsics, sparse points, per-image depth ranges,
   covisibility graph, unregistered images (they fall back to the 2D guide).
5. Covisibility replaces the match-count threshold of `matching_lowres`.
6. New strategy `coarse_reconstruction`, also usable alone as a quick SfM preview.

### 8 — `feature/guided-matching`
1. Per pair: relative pose and fundamental matrix from the coarse model.
2. Per tile of image 0: depth range from the coarse points; tile corners back-projected at
   min/max depth and projected into image 1 → window covering the epipolar segments.
3. Detector-based: match the tile's features only with image-1 features in the window.
4. Detector-free: warp the window with the homography of a plane fitted to the tile's
   points, so non-rotation-invariant matchers work on UAV/oblique pairs; with `affine-loma`
   the local affines give the rectification directly, also for unregistered images.
5. Sampson (epipolar) filtering before verification.
6. Final model: triangulate full-resolution matches with the coarse poses + bundle
   adjustment in pycolmap; full mapping as fallback.
7. Per-image caching of tiles/descriptors; compare with PRESELECTION and
   PRESELECTION_AFFINE_TRANSFORM.

### 9 — `feature/oom-guard` (done, PR #122)
OOM was handled ad hoc in 5 places. Added `utils/oom.py` with `is_oom(exc)` (CUDA/MPS,
OpenCV, `MemoryError`) and `oom_guard(step, item, params, on_oom, report)` around extraction,
pair matching (tile errors propagate to it) and reconstruction (always re-raises). On OOM: free memory, log step, item and parameters with
suggestions; `on_oom: skip | raise` (default skip, config file only); failed items in
`oom_report.json`. `RetryPolicy` is an interface only (automatic retry is in "later").

### W — `chore/thirdparty-and-weights`
One policy for **third-party code** and **model weights**: where it lives, how it is licensed,
how it is fetched. Today: ~600 MB tracked under `src/`, weights loaded from repo paths, code
vendored with local patches, licences in `LICENSES/` with gaps. Not legal advice: every
licence marked *verify* must be read upstream before the step is finalised.

**Why not git submodules for everything**
- Imports are package-relative (`from ..thirdparty.X`); submodule content is not in the
  wheel/sdist unless CI checks it out, and `pip install git+...` needs `--recurse-submodules`.
- Several copies are patched (`alike` imports restructured, `LightGlue` + `rdd_sparse` and
  default configs, `RoMa` grayscale, `SuperGlue`/`superpoint` fix, `hloc` subset): each would
  need a fork to maintain; upstream layouts are not installable packages.
- Submodules *are* the right tool for code we must not redistribute (tier 2 below).

**Policy by licence (decide the tier of each component, table to fill in the PR)**
| Tier | Licence | Components (from `LICENSES/` and the tree) | Code | Weights |
|---|---|---|---|---|
| 1 permissive | MIT, BSD, Apache-2.0 | LightGlue, ALIKED, alike, DeDoDe, RoMa (DINOv2 Apache), accelerated_features (XFeat), rdd, se2loftr, SuperPoint_open, hloc, kornia-based | vendored, **code only** (no weights, notebooks, figures); keep `LICENSE`; per-component `VENDORED.md` (upstream URL, pinned commit, licence, list of local patches); Apache-2.0 files we modified get a change notice. Replace by a PyPI dependency when unpatched and available (e.g. through kornia: *verify*) | downloaded on first use; mirror allowed |
| 2 restricted or unclear | non-commercial, academic-only, none | **kept (decided):** SRIF (no licence = all rights reserved), RIPE (Fraunhofer: non-commercial evaluation/research use only), LiftFeat (no `LICENSE` in tree, *verify upstream* `lyp-deeplearning/LiftFeat`); SuperPoint Magic Leap and DISK weights (*verify*). **Removed (decided):** SuperGlue (Magic Leap, non-commercial research) | kept components are **not shipped in the wheel/sdist** and ideally not redistributed by us: optional **git submodule at upstream** or a documented upstream install, with a clear error if missing | downloaded **from upstream only**, never mirrored; licence notice logged at first download |
| 3 external package | any | kornia, pycolmap, etc. | `pyproject.toml` dependency or extra | handled by the package |

**Done (first commit of this branch):** SuperGlue removed: matcher, `superpoint+superglue` config, hloc matcher/confs and the unused `hloc/pipelines`, docs and README note. Its `models/superpoint.py` is the SuperPoint network used by the `superpoint` extractor and by hloc/pair selection, so it moved to `thirdparty/SuperPoint_magicleap/` (with its licence). Both it and `LightGlue/lightglue/superpoint.py` carry the Magic Leap banner and differ in details (descriptor shape, border removal order, sampling), so switching to a single implementation needs a results comparison: open item, with the SuperPoint licence question.

**hloc pruned:** `thirdparty/hloc` went from 68 files to 14 (about 1.5k lines): only what DIM imports remains (SuperPoint and DISK wrappers, global-descriptor extractors, `extract_features`, `pairs_from_retrieval`, their `utils`). Unused scripts, pipelines, matchers, D2-Net/R2D2/DoG extractors and the matching `confs` are gone. Next: remove hloc completely (SuperPoint wrapper duplicated in `extractors/superpoint.py`, DISK from LightGlue/kornia, retrieval rewritten on DIM's own extractors; keep an Apache notice). The broken `dir` retrieval option (missing `dirtorch`) was removed. Full removal: step H.

**Decisions taken:** SuperGlue is removed (code, weights, `matchers/superglue.py`, config
and docs entries; LightGlue replaces it). SRIF, RIPE and LiftFeat are kept as minor
approaches (SRIF for multi-modal matching).

**What "kept" means for tier 2** (to confirm in the audit): the three are *not* in the PyPI
wheel/sdist, and their code leaves our tree where possible (submodule at upstream, installed
only on request: `git clone --recurse-submodules` or an extra that points to the upstream
repo), with a clear "not installed, see docs" error. Their licences restrict use to
non-commercial/academic work, so docs and the first-use notice must say so; the BSD-3
`LICENSE` of DIM does not cover them (it already says so). If a submodule is not practical
(RIPE and LiftFeat are patched/imported as packages), ask the authors for permission to
redistribute and keep them vendored but excluded from the distributions.

**SRIF is different: it is a prebuilt Windows executable**, not Python code. The tree holds
`SRIF.exe` (84 KB) and `opencv_world345.dll` (75 MB, **needed by the exe**: my earlier note
that the DLL could be removed was wrong); `matchers/srif.py` runs
`./src/deep_image_matching/thirdparty/SRIF/SRIF.exe` through `subprocess` with a relative
path (works only from the repo root, on Windows) and writes `matches.txt` inside the package
folder. There is no licence, so redistributing the binary is the riskiest item of the tree.
Plan: (a) ask the authors (`LJY-RS/SRIF`) for a licence or permission; (b) take the binary
from a user-provided location (`DIM_SRIF_EXE` or config key) or from an upstream release if
one exists (*verify*), not from the tree, with the weights-style first-use download only if
the licence allows it; (c) write its output to a temporary directory; (d) clear error on
non-Windows or when the binary is missing.

**Weights (same policy)**
- `utils/weights.py` with a registry `WEIGHTS: dict[str, WeightSpec]` and
  `get_weights(name) -> Path`. `WeightSpec(url, sha256, license, redistributable, mirror=None)`.
- Download with `torch.hub.download_url_to_file(url, tmp, hash_prefix=sha256)` into
  `DIM_WEIGHTS_DIR` or by default `torch.hub.get_dir()/checkpoints` (reuses LightGlue/kornia
  downloads, honours `TORCH_HOME`); write to a temp file then rename; retry on a bad hash.
- Order: mirror (tier 1 only, a GitHub Release of this repo, e.g. `weights-v1`) then upstream.
  Start with upstream-only and add the mirror only for URLs that break.
- Optional Hugging Face source (`hf_repo`, `hf_file`) if `huggingface_hub` is installed.
- CLI `python -m deep_image_matching.weights [--all | NAME ...]` to pre-download (Docker,
  clusters, CI). Adding a new approach = one registry entry + one `get_weights()` call.
- Loaders to switch (today read from repo paths): `matchers/lighterglue.py` (`xfeat-lighterglue.pt`), LiftFeat (`MODEL_PATH`),
  `extractors/superpoint_open.py`, ALIKED and ALIKE (vendored `../models/{name}.pth`),
  `rdd_sparse.py` (`RDD-v2.pth`, not even in git today). SE2-LoFTR: download into the cache,
  not into the package folder. Already downloading (no change): LightGlue, RoMa, DeDoDe, XFeat
  hub, kornia models, NetVLAD, CosPlace, OpenIBL. Check that the vendored `xfeat.pt` and
  `superpoint_v1.pth` copies are unused.

**Sub-steps (can be separate PRs, in this order)**
1. **Audit:** fill the tier table (read each upstream licence); add the missing `LICENSES/`
   entries (XFeat, RDD, SE2-LoFTR, RIPE, LiftFeat, ALIKE); write `thirdparty/README.md` and
   one `VENDORED.md` per kept component (upstream, commit, patches).
2. **Weights module** + CLI + loaders + tests (mocked download: hash verified, cache reused,
   corrupt file retried; registry has licence and no duplicate filenames; no real downloads in CI).
3. **Remove from the tree:** weights, `*.ipynb`, figures/gifs/mp4, `se2loftr` checkpoint,
   `SuperGluePretrainedNetwork`, `matchers/superglue.py` and its config/docs/tests;
   move `SRIF` (exe + DLL), RIPE and LiftFeat out of the tree as decided in 1 (submodule or
   external install).
4. **Packaging:** hatch excludes `**/*.pth`, `**/*.pt`, `**/*.ckpt`, `**/*.dll`, `**/*.ipynb`,
   images for wheel and sdist; wheel expected a few MB; CI size guard already fails above 100 MB.
5. **CI/docs:** cache the weights folder with `actions/cache`; document location,
   `DIM_WEIGHTS_DIR`, the pre-download command and the licence of each approach.

**Acceptance:** `pip install` of the built wheel in a clean venv, then every approach runs
after its first-use download (and offline after `--all`); wheel and sdist well under 100 MB;
every shipped file has a documented licence; no weights in the tree.
Does not shrink the clone (history keeps the blobs): see step 10 part 2.

### H — `refactor/remove-hloc`
Remove `thirdparty/hloc` (14 files left after the prune). DIM uses it for three things only;
none needs a vendored copy. Independent of W; do it before or after, in its own PR.

**What uses hloc today**
| Use | hloc file | Callers | Replacement |
|---|---|---|---|
| SuperPoint wrapper | `extractors/superpoint.py` | `pairs_generator.py`, `low_resolution.py`, `matchers/matcher_base.py` (2x), `matchers/superpoint_lightglue_pair.py` | `SuperPoint` class already in `extractors/superpoint.py` (same code) |
| DISK wrapper | `extractors/disk.py` | `extractors/disk.py` | call `kornia.feature.DISK.from_pretrained` directly (what the wrapper does) |
| Image retrieval | `extract_features.py`, `pairs_from_retrieval.py`, `utils/{io,parsers,base_model,read_write_model}`, hloc copies of the NetVLAD/CosPlace/OpenIBL extractors | `image_retrieval.py` (via `pairs_generator.retrieval`), `scripts/globaldes_kmeans.py` | rewrite on DIM's own `extractors/{netvlad,cosplace,openibl}.py`, which already exist as duplicates built on `utils/hloc_base_model.py` |

**Steps**
1. **Equivalence reference (before touching code):** with the current code, save on a few
   images (e.g. `assets/pytest`, `example_temple_baal`): SuperPoint keypoints/descriptors for
   each `sp_cfg` used by the callers, DISK features, and the retrieval pairs for NetVLAD
   (needs the weights download). Keep them outside git.
2. **SuperPoint:** callers import `SuperPoint` from `extractors/superpoint.py`. Defaults
   differ and must be passed explicitly: hloc `fix_sampling=True` and
   `keypoint_threshold=0.001`, DIM's copy `False` and `0.005`; the callers set
   `nms_radius`, `max_keypoints`, `keypoint_threshold` but **not** `fix_sampling` (so they
   rely on `True`). Also replace the module-level monkeypatch
   `superpoint.sample_descriptors = ...` (it changes the sampling for every SuperPoint in the
   process once one instance with `fix_sampling=True` exists) with a per-instance option in
   `thirdparty/SuperPoint_magicleap/superpoint.py`. Check outputs equal the reference.
3. **DISK:** inline the kornia call; check outputs equal the reference.
4. **Retrieval:** rewrite `image_retrieval.py` (about 100 lines, no h5 file):
   read images (resize to 1024 on the long side, as hloc `resize_max`), run the DIM global
   extractor in batches of 1, stack descriptors, similarity `desc @ desc.T`, top-`k`
   (`max_track_length = 10` today) per image, drop self-pairs and duplicates, return the list
   of pairs. Also expose `extract_global_descriptors(imgs_dir, name)` for
   `scripts/globaldes_kmeans.py`. While there: today `ImageRetrieval` does
   `shutil.rmtree(outs_dir)` on the pairs output folder and calls `quit()` on errors; use a
   subfolder or none, and raise instead.
5. **Delete** `thirdparty/hloc`. Keep `LICENSES/HLOC` and a header in
   `utils/hloc_base_model.py` saying it is adapted from hloc (Apache-2.0); consider renaming
   it to `utils/base_model.py`. Replace the "Powered by hloc" README badge with a credit line
   in the acknowledgements.
6. **Tests (short):** top-k pair logic with a fake extractor (no download); SuperPoint
   defaults and `fix_sampling` per instance; the existing SP+LG pipeline tests; one
   `slow`-marked retrieval test with real NetVLAD weights.

**Acceptance:** no import of `hloc` left; SuperPoint and DISK outputs identical to the
reference; retrieval pairs equal to the reference for NetVLAD (or differences explained);
`pip install` of the built wheel works in a clean venv; `thirdparty/hloc` gone.
Risk: medium (retrieval has no test today). Size: S–M.

### 10 — `chore/slim-repo`
Depends on step W, which removes the weights, notebooks and tier-2 code from the tree; what is left here is the history rewrite and anything W did not cover.

**Measured on 2026-12-14** (read-only check): the packed repository is 554 MB (GitHub reports
567 MB; a clone downloads about that). Of the blob data, 492 MB is in the **current `master`
tree**, only 4 MB is in `master`-only history, and 84 MB is on other refs. So the weight is
mostly files that are still checked in, not old history.

| Candidate (unique blobs, compressed) | Size | Safe to remove? |
|---|---|---|
| `SuperPoint_open/notebooks` and paper PDF | 141 MB | yes: not code, not used by DIM (the extractor `superpoint_open.py` only needs the Python files and `superpoint_v6_from_tf.pth`, 5 MB) |
| SuperGlue weights `superglue_indoor/outdoor.pth` | 89 MB | yes: SuperGlue is removed in step W |
| `se2loftr_weights/8rot.ckpt` | 84 MB | yes: not in `master` history; held by tags `0.0.1` and `archive/deep_matching_v0` only |
| `SRIF/opencv_world345.dll` (Windows binary) | 28 MB | **no, SRIF.exe needs it**: SRIF is kept; it moves out of the tree in step W |
| demo gifs/mp4 inside `thirdparty/` | 33 MB | yes: not used by DIM |
| `docs/assets/temple_superglue.gif`, `temple_rsift.gif` | 41 MB | yes if `docs/index.md` drops them; README does not use them |
| **Total** | **~415 MB (75% of the pack)** | |

Kept on purpose (loaded at runtime): `xfeat*.pt`, `LiftFeat.pth`, `aliked-*.pth`,
`superpoint_v1.pth`, `superpoint_v6_from_tf.pth`.

Two parts, in this order:
1. **PR on `master`, no history rewrite (low risk).** Delete the candidates from the tree
   (done in step W together with the weights download). Shrinks
   the checkout and every future diff, but **not the clone**: history keeps the blobs.
   Do it together with or right after step 1 (deprecations).
2. **History rewrite (high risk, optional).** `git filter-repo --invert-paths` on the paths
   above (+ `--strip-blobs-bigger-than 5M` after listing what it would drop), then
   force-push `master` and the tags. Expected pack ~140 MB. Costs and risks:
   - all commit hashes on `master` change: the 76 forks, open PRs (#76, #87), local clones,
     links to commits in issues, and the release tags are invalidated (tags `0.0.1`
     … `2.1.0` would be rewritten too, or the 84 MB checkpoint stays alive in `0.0.1`);
   - GitHub keeps the old objects reachable through `refs/pull/*` and caches, so the server
     size drops only after a GitHub Support garbage collection (ask them);
   - everybody must re-clone; local work must be rebased on the new history.
   Do it only once, at a major release (e.g. 3.0), after merging pending PRs, with a
   freeze announced to the other developers, a full backup mirror (`git clone --mirror`)
   and a dry run on a copy first. Not worth it if the team is happy with a ~550 MB clone;
   cheaper alternatives for users: `git clone --depth 1` or `--filter=blob:none`.

### B — `test/benchmark-datasets` ⏸ (on hold)
Instead of a small asset test suite, the team will build a robust set of benchmark
datasets to evaluate every release and save quantitative statistics for every approach
(pipeline × tiling mode × settings). To agree with the team before restarting: datasets
(starting point: `example_cyprus` rotated image, `example_mascotte` tiny images,
`example_nadar` archival, `example_sacre_coeur` mixed sizes, `example_temple_baal` scale and
alpha, `example_thermal` cross-modal, `pytest` smoke), where they are stored, metrics (time,
verified matches, registered images, reprojection error, accuracy where ground truth exists),
report format, where per-release results are kept. The `assets` marker is already registered.

### C — `chore/light-ci-tests` ⬜
CI must stay fast enough to run on every PR, so it only runs light tests; heavy evaluation
is run locally by the developers (step B).
- **CI (always, CPU):** unit tests plus a smoke pipeline on `assets/pytest` (3 images, 352 KB)
  with the cheapest extractors/matchers (SIFT/ORB brute force, SuperPoint+LightGlue at low
  resolution). Assert only that it runs and returns matches, not on quality.
- **Marker split:** tests that are slow or need weights/GPU (`roma`, `se2loftr`, `dedode`,
  tiling with learned matchers) get a `slow` marker (next to `gpu` and `assets`); CI runs
  `pytest -m "not slow and not gpu and not assets"`. Developers run `uv run pytest` for all.
- **Trimmed matrix:** PRs run `ubuntu-latest` × Python 3.13 only; `master` pushes and manual
  runs use the full 3 OS × 2 Python matrix.
- **Weights:** cache the downloaded weights in CI (`actions/cache`) so they are not
  re-downloaded at every run; check the first run for timing.
- **Local benchmarking:** the datasets (`example_*`) and metrics of step B are run by hand
  (`pytest -m assets` or a script), results saved per release; never part of CI.
- **Done when:** a PR run takes a few minutes, and `CONTRIBUTING.md` documents the three
  levels (CI light, local full, benchmark).
