# Roadmap

Short status view. How each step is implemented: [implementation.md](implementation.md).
One branch and one PR per step, from `master`. Status: ✅ done · 🔄 in review · ⬜ to do · ⏸ on hold.

## Why DIM next to pycolmap

pycolmap already covers database/model I/O, verification, SfM, triangulation and some learned
features, so DIM does not duplicate it: geometry moves to pycolmap and DIM focuses on
(1) matchers beyond pycolmap, (2) high-resolution images (tiling, coarse-to-fine),
(3) semi-dense matches in SfM, (4) hard cases (UAV rotations, thermal, archival),
(5) exports (Metashape, MicMac, openMVG), (6) benchmarking.

## Steps

| # | | Branch | Scope | Needs |
|---|---|---|---|---|
| 1 | ⬜ | `chore/torch-upgrade` | torch/kornia upgrade, remove deprecated APIs, deprecation warnings | 0 |
| 2 | ⬜ | `refactor/pycolmap-storage` | pycolmap database as storage, evaluate dropping h5 | 0 |
| 3 | ⬜ | `feature/lowres-matching` | cached low-res matching, one API and config key | 0 |
| C | ⬜ | `chore/light-ci-tests` | light tests on every PR, full benchmarking local | 0 |
| 4 | ⬜ | `refactor/pycolmap-reconstruction` | reconstruction, triangulation, cameras, exports on pycolmap | 2 |
| 5 | ⬜ | `refactor/tiler` | tiles without copying pixels, grid mode, autotiling | 0 |
| 6 | ⬜ | `feature/matchers-2026` | LoMa, FlexGlue, RoMa v2, SIFT+LightGlue | 3 |
| 7 | ⬜ | `feature/coarse-reconstruction` | coarse SfM to guide matching | 3, 4 |
| 8 | ⬜ | `feature/guided-matching` | full-res matching guided by the coarse model | 5, 7 |
| W | ⬜ | `chore/thirdparty-and-weights` | licence tiers for third-party code, weights downloaded on first use, remove weights and large files from the tree | 0 |
| H | ⬜ | `refactor/remove-hloc` | remove the vendored hloc (SuperPoint/DISK wrappers, retrieval rewritten on DIM's own extractors) | 0 |
| 10 | ⬜ | `chore/slim-repo` | optional history rewrite (the tree cleanup is in W) | W |
| B | ⏸ | `test/benchmark-datasets` | shared benchmark datasets and metrics | 0 |

Later: pycolmap-native pipelines, dense module, time series / fixed cameras, automatic OOM
retry, SE2-LoFTR removal.

## Backlog (not scheduled)

Priority: very large datasets (#29) · subpixel refinement of matches · speed on large sets
(partly steps 3, 8).

- Bugs: duplicated tile matches in the COLMAP database (#8, steps 2 and 5) · kornia with >1000
  images (re-test after step 1) · DeDoDe/RoMa without CUDA (re-check) · GUI broken with the
  new config.
- Features: 16-bit images (#42) · keep match confidence (#22) · images from subfolders ·
  per-subfolder cameras (#45, step 4) · masks during extraction · drop unmatched features
  (#30, step 2) · auto-download of all weights (step W) · steerers + DeDoDe · more
  hand-crafted features (AKAZE, affine SIFT) · better visualization and documentation.

## Needs a decision 🔶

Nothing here has been changed in the code.

- **Decided:** SuperGlue removed (licence); SRIF, RIPE and LiftFeat kept as minor approaches
  but kept out of the PyPI package (step W). SuperPoint-open and SE2-LoFTR stay supported (docs
  commits `273f91f`, `2a029f8`); step 1 deprecates only LoFTR, ORB, KeyNet+AffNet+HardNet
  and removes `alike`: confirm that list.
- **Probably obsolete:** Hydra for configuration (not a dependency) · the pydegensac >10000 tie-points issue
  (MAGSAC is the default now) · "scripts cannot import modules" (re-test) · Silk features,
  Pix4D OPF, Meshroom (not in the plan) · Docker Hub workflow (image is environment-only).
- **Cleanup candidates:** `scripts/temp/` (6 scratch files tracked in git, including
  `deleate_static_matches.py`), `scripts/historical/`, `show_matches_x1y1x2y2format.py`.
- **GUI** (`gui.py`): broken, Tk only, not in the roadmap: fix, rewrite or remove.
- **Step W (licences, hosting):** submodule vs vendored-but-excluded for SRIF/RIPE/LiftFeat ·
  contact the SRIF authors for a licence · where the SRIF binary comes from · mirror of weights
  (see implementation.md).
- **History rewrite** (step 10, part 2): needs the team; it breaks forks and hashes.
- Open design choices: default low-res backend (after the step-6 benchmark) · replacing h5
  with direct pycolmap writes (step 2) · benchmark datasets and metrics (step B).

## Rules for every PR

- Small enough to review; `master` is never left broken.
- Light tests pass in CI; full tests on CPU and on the GPU workstation before merging.
- PRs that change results compare against `master` on the example datasets.
- User-facing changes (options, removed pipelines) are listed in the PR description.
