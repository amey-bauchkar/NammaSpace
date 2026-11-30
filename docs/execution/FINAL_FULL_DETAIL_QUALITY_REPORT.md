# Final full-detail quality report: 2026-11-29 room (2026-11-30, HP OMEN, RTX 5060 Laptop 8 GB)

## Outcome

- New model: `projects/3d-scan-2026-11-29-v2-23d387` ("3D scan 2026-11-29 - new camera solve (v2)").
  Trained PLY `runs/jana/full2/room.ply` (2,490,725 splats, sha256 55114f24...); packaged SPZ 2,137,648 splats,
  82.8 MB, sha256 51b4eba6... . Mesh, navigation, collision, POIs, scale and frame are byte-identical to the source
  package (replace_splat.py check). The old project is untouched.
- Main cause of the old blur and ghosting: camera positions (see LATEST_ROOM_FORENSIC_REPORT.md). Second cause: the
  SPZ export rounded view-dependent colour.
- AFE runs end to end on the real room and rolled back every repair (evidence too thin, below).

## Final test (39 photos sealed until the candidate was frozen, opened once, now retired)

Protocol `runs/jana/final/protocol.json`. The old model trained on these 39 photos and its cameras for them were
solved from their own pixels; the new model never saw them. Every comparison below favours the old model.

| | PSNR as given | PSNR colour fit | PSNR camera fit | SSIM camera fit | LPIPS colour fit | LPIPS camera fit | Sharpness vs photo |
|---|---|---|---|---|---|---|---|
| Old PLY (1.97 M) | 20.06 | 23.49 | 26.67 | 0.852 | 0.388 | 0.368 | 0.55 |
| Old SPZ, shown in Studio (1.58 M) | 20.11 | 22.95 | 25.50 | 0.842 | 0.413 | 0.395 | 0.54 |
| **New PLY (2.49 M)** | 18.85 | 21.76 | 23.91 | 0.826 | **0.379** | **0.355** | **0.68** |
| **New SPZ, shown in Studio (2.14 M)** | 18.85 | 21.76 | 23.94 | 0.825 | **0.379** | **0.356** | **0.68** |

- Perceptual similarity (LPIPS) and sharpness improve in both forms; the new SPZ now equals its PLY.
- PSNR is lower for the new model: the old one memorised these exact photos. On held-out photos for both (the pose
  test, same recipe and photos), the new camera solve gains 1.0 dB.

## Same-viewpoint walkthrough (identical cameras in the model frame, both packages)

`runs/jana/walk/` (12 views at 1.6 m eye height; private). New is clearly better at the marble TV wall, the arched
doorway and passage (old smear gone), cabinet edges and ceiling light over the dining table, the wardrobe and the passage
paintings. Remaining: one dining chair smeared; nose-to-wall views at the far end blurry in both (no photo saw those
walls from there). Studio start view (the old recording's frames 001-030): now clean.

## Mesh agreement

| | Within 2 cm of mesh | Within 5 cm | Median |
|---|---|---|---|
| Old | 17 % | 44 % | 5.8 cm |
| New | 30 % | 65 % | 3.5 cm |

## Viewer (Studio, Chrome in the app's browser pane, hidden)

New: loads 2,137,648 splats, no errors, splat load 2.1 s (old 0.95 s), 23-28 fps vs old 20 fps in the same hidden pane
(throttled; real fps on a visible window was not measured). The HUD names the photoreal layer.

## AFE on the room (`runs/jana/afe4/ledger.json`)

Detection on 91 training photos -> 4,261 cells seen, 96 consistently defective -> 9 regions, 6 tried. Each repair
was judged on the 1-7 truly held-out dev photos that show it plus every 4th of its training photos (left out of the
repair; the input model trained on them, so they favour it).

| Region | Held-out photos | LPIPS gain there | Borrowed photos | PSNR change there | Decision |
|---|---|---|---|---|---|
| 0 | 4 | +0.074 | 13 | -2.05 dB | rolled back |
| 1 | 3 | +0.029 | 12 | -3.34 dB | rolled back |
| 2 | 1 | +0.109 | 9 | -4.30 dB | rolled back |
| 3 | 3 | +0.107 | 8 | -2.51 dB | rolled back |
| 4 | - | gate passed on LPIPS | - | -0.40 dB overall | rolled back |
| 5 | - | - | - | -2.69 dB overall | rolled back |

Every repair improved the truly held-out photos, but 1-4 of them per region cannot support a decision and the
borrowed photos are biased against repairs; by design (false accepts cost more than false rejects) nothing was kept.
To let AFE accept repairs, a capture needs a larger held-out set spread over the room (for example 10 % instead of 5 %)
or a base model trained without the borrowed photos.

## Configuration

Poses: `reconstruct_multipass.py` (ARKit anchors, ALIKED + LightGlue matching, LiDAR loop closure, pose graph, bundle
adjustment rescaled onto the graph). Training: `train_splat.py --iters 40000 --max-side 1024 --strategy default
--opacity-reg 0 --scale-reg 0 --sparse-cams --pose-opt --appearance --depth-weight 1.0 --reset-every 1000000
--cap 2700000 --sh-degree 3 --checkpoint-every 4000`, 2.4 M LiDAR seeds at 1 cm; 69 min, peak 4.1 GB allocated,
6.1 GB on the card, 68 C.

## Regression results

Python 570 passed, 22 skipped, 3 errors (the 3 real-COLMAP tests in test_training_ba.py, run while AFE held the GPU;
alone they pass: 3 passed, 1 skipped). Web 44 passed, 8 skipped. Splat-env tests 14 passed. GPU kill-and-resume passed.

## Limits

- Photos are 1024 x 768 at ISO ~3200: "4K-class" detail is not in this capture. Rendering at 4K would only upscale.
- Fine detail on chairs and small objects stays soft; the ceiling above eye level is weakly observed.
- PromptDA, VGGT and AnchorSplat did not run (blockers in AFE_COMPLETENESS_AND_MODEL_AUDIT.md).
- Real frame rate on a visible window, search and path planning (this room has no POIs) not checked.

## One-command route validated

`reconstruct_multipass.py jana_2.zip --work runs/jana/mp --exclude heldout.txt --check dev.txt --afe` (trained model
reused) exited 0: bundle adjustment reused and rescaled (0.900 -> graph), poses identical to the trained model's
(max difference 0.0), 39 check photos placed, AFE found the same 9 regions and made the same 6 roll-back decisions.
Fixed on the way: a re-run crashed on bundle-adjustment folders left by the earlier failure (multipass.bundle now reuses
a finished result).

## Second round (2026-11-30 afternoon): v3

The user saw no improvement in v2. Audit findings and fixes:

- The model fitted its training photos (29.0 dB, error flat from centre to corner: no lens-distortion bug) but only
  23.5 dB on held-out photos: it learned the ISO ~3000 noise and view-specific splats. The viewer is not the cause
  (Spark applies the same antialias compensation and view-direction SH as training).
- Capture check: compared raw ARKit poses with a mesh built from ARKit's corrected poses (53 % within 2 cm, "error");
  with anchor poses 66 %, without mesh_info.json (estimated alignment) 67 %; status now ready. Fixed in polycam_report.
- Studio's photoreal route trained on raw ARKit poses and, for large scans, the COLMAP fine-tune (-1.0 dB): now
  anchors + LiDAR loop closure + bundle adjustment (multipass) by default.

8k-step tests (39 dev photos, LPIPS colour fit; current recipe 0.457): 640 px 0.440, MCMC + penalties 0.451,
visible-splat penalties 0.453, fast turns left out 0.452, depth weight 3x 0.471 (dropped), combined 0.431.

v3 = combined recipe, 40k steps: `projects/3d-scan-2026-11-29-v3-23d387`, PLY `runs/jana/full3/room.ply`.

| Dev photos (never trained on) | LPIPS colour fit | LPIPS camera fit | Sharpness | Mesh within 5 cm | Viewer file |
|---|---|---|---|---|---|
| Old (trained on them) | 0.395 (SPZ) | 0.376 | 0.54 | 44 % | 1.58 M, 28 MB |
| v2 | 0.362 | 0.349 | 0.65 | 65 % | 2.14 M, 83 MB |
| **v3** | **0.325 (SPZ)** | **0.308** | **0.75** | **74 %** | **0.99 M, 42 MB** |

By eye from identical walking viewpoints v3 is close to v2: cleaner in places, a few more dark flakes on walls the
camera passed very close to (present in the trained PLY, not caused by the export). Studio: loads with no errors,
0.94 s, 30 fps in the hidden pane (v2 23-28, old 20). The final-test set was already used for v2 and is retired, so
v3 has development numbers only. The v3 recipe is now the default in reconstruct_multipass.py and Studio's route.

## v4 test (rejected)

v3 recipe + flat discs aligned to LiDAR normals (`--flat-reg 3 --normal-reg 1.0`) + free-space carving, 40k steps,
cap 2.5 M (1.89 M final): dev LPIPS colour fit 0.331 vs v3 0.324, sharpness 0.73 vs 0.75. Close-ups mixed: some walls
and ceilings slightly cleaner, the dining ceiling light grows shards. The 8k-step gain (0.417 vs 0.431) did not hold at
40k steps. v3 remains the best model; the options stay opt-in. Watchdog stops during these runs came from another
GPU user (PyTorch reserved <= 4.9 GB while the card read 7.5 GB); runs now resume automatically from checkpoints.

## Research follow-up (2026-11-30 evening)

Research report: `reports/Indoor splat novel view quality.md` (notes in `research_notes/`). Tried its cheapest fix:
Mip-Splatting 3D size floor baked into v3 (no retraining; floor from 640 px focal: median 0.81 mm; from 1024 px:
0.51 mm). Dev LPIPS 0.352 / 0.340 vs v3 0.324; close-ups unchanged by eye. The close-up smears are centimetre-scale
under-constrained surfaces, not sub-pixel aliasing, so the floor has nothing to fix here. Not adopted (script kept
privately at runs/jana/size_floor.py). Spark's defaults (blurAmount 0.3, preBlur 0) already match antialiased training.
The report's "check the SPZ for shards" was already answered: the shards appear in renders of the trained PLY.
