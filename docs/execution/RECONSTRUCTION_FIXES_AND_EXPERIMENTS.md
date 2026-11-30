# Reconstruction fixes and experiments (2026-11-30, HP OMEN, RTX 5060 Laptop 8 GB)

Room: `projects/3d-scan-2026-11-29-20-45-20261129-23d387`. Private work folder: `runs/jana/` (git-ignored).
Split frozen before any matching or training: `runs/jana/splits.json` (train 724, dev 39, final_test 39, 3-frame
clusters through the walk), sha256 44df9063... . Dev photos were used for every choice below; final_test stayed sealed.

## Verified bugs and fixes

| # | Defect | Evidence | Fix | Regression protection |
|---|---|---|---|---|
| 1 | The SPZ writer rounded view-dependent colour (spherical harmonics) to 4-5 bits | Field-by-field test on the old model, 39 dev photos: SH rounding alone costs 0.30 dB and 0.017 LPIPS; the opacity filter, scale, rotation, colour and alpha bytes cost nothing (`runs/jana/spz_fields.py`) | `splat_spz.ply_to_spz(sh_bits=(8, 8))` by default; the SPZ format already stores a byte per coefficient | `tests/test_splat_spz_sh.py` |
| 2 | Studio's LiDAR route ignores ARKit's own corrections (`anchor_updates/`) and its COLMAP "fine_tuned" refinement moves photos a median 10 cm, up to 39 cm | `capture/poses/report.json`; pose test below: the old poses lose 1.0 dB / 0.048 LPIPS to the new solve on identical training | Use `reconstruct_multipass.py` (anchor poses + LiDAR loop closure + pose graph + bundle adjustment); it now accepts Polycam raw-data zips | existing `test_multipass.py`, `test_loop_closure.py` |
| 3 | `multipass.bundle` rejected any bundle-adjustment scale change beyond 3 %, which crashed this room (BA drifted to 0.90) although the result is put back on the LiDAR-metric graph by a similarity | Rescaled BA beat the pose graph: 21.81 vs 21.29 dB, LPIPS 0.457 vs 0.486 | Guard widened to 0.8-1.25 (gross collapse only); reconstruct_multipass falls back to the pose graph if BA is still rejected | - |
| 4 | Checkpoint saving pushed the driver's reserved memory from ~5 to 7.45 GB on an 8 GB card | Watchdog stop at step 4000 exactly at the save | `torch.cuda.empty_cache()` before each save (train_splat.py) | - |
| 5 | The old route trained on every photo and kept none back: no fidelity measurement existed | `room.json` "held_out": 0 | New route keeps a frozen dev / final_test split; `--check` photos placed by neighbour corrections | - |

## Pose test (8,000 steps, identical photos, seeds and recipe; scored on the 39 dev photos)

| Camera positions | PSNR as given | PSNR colour fit | PSNR camera fit | LPIPS colour fit | Sharpness |
|---|---|---|---|---|---|
| Old run's ("fine_tuned", COLMAP nudged) | 18.87 | 20.81 | 21.62 | 0.505 | 0.475 |
| New pose graph (anchors + 3,918 LiDAR loop closures) | 19.06 | 21.29 | 22.42 | 0.486 | 0.482 |
| **New, bundle adjusted, rescaled to the graph** | **19.50** | **21.81** | **22.72** | **0.457** | **0.533** |
| Same, PromptDA depth prior instead of LiDAR (714 of 724 photos) | 19.41 | 21.71 | 22.75 | 0.458 | 0.540 |
| Same, SH degree 1 instead of 3 | 19.38 | 21.66 | 22.55 | 0.467 | 0.540 |

The old poses' dev cameras were solved by COLMAP from those same photos; the new ones were placed without their
pixels. The comparison is therefore biased toward the old poses, and they still lose.
Pose solve: 722 of 724 photos in one verified match graph; loop closure accepted 4,143 / 3,918 LiDAR-checked pairs
(1,115 / 2,663 look-alike pairs rejected); BA median reprojection is reported in `runs/jana/mp/bundle`.

## Full-length training

| Run | Settings | Outcome |
|---|---|---|
| full | SH 3, cap 3.2 M, 40k steps | stopped by the 7.0 GB GPU watchdog at step 4,000 (checkpoint save) |
| full (resumed) | same | stopped again at step 10,750: 3.1 M splats, 7.25 GB reserved |
| full2 | SH 3, cap 2.7 M, 40k steps, checkpoints with cache release | see the final report |

Commands: `runs/jana/run_posetest.ps1`; trainer flags as in the table plus `--strategy default --opacity-reg 0
--scale-reg 0 --sparse-cams --pose-opt --appearance --depth-weight 1.0 --reset-every 1000000 --max-side 1024`.

## Not run

- Blur-aware training, native-resolution crops (photos are only 1024 x 768, the trainer's native size already).
- Block training (one model fits).
