# HP Omen reconstruction and fidelity report (28–29 November 2026)

Branch `hp-omen/gpu-fidelity` (local only; nothing pushed, deployed or uploaded).
Machine-readable state: `docs/execution/HP_OMEN_EXECUTION_STATE.json`. Decisions: `docs/execution/HP_OMEN_JOURNAL.md`.

## 1. Executive summary

- **The new full-lab model is clearly better than the old ones when walking through it.** From 16 identical
  walkthrough positions, racks, desks, chairs and walls are coherent where the old models smeared or ghosted them.
  Bright translucent haze splats fell from 352,809 (old "joined") to 94,562.
- **Main cause found: camera positions drifted by up to 20–50 cm** within and between the two scan passes. The
  pipeline also never read ARKit's later drift corrections.
- **Fix:** LiDAR-metric loop closure over both passes, then bundle adjustment.
- **It is not photo-sharp.** Ceiling mottling, soft surfaces and smeared rack tops remain.
- **Per-view scores are mixed** (section 7): better than the old model from a given camera position, worse than it
  when the camera may move to fit and the old model had trained on that very photo.
- **The laptop reset twice** with fatal hardware errors under training load. The cause is not determined (section 3).

## 2. Hardware and environment

| Item | Value |
|---|---|
| Laptop | HP OMEN 16-am0xxx, Windows 11, BIOS F.13 |
| GPU | NVIDIA **RTX 5060** Laptop 8 GB (the brief said 5050), driver 616.64 |
| CPU / RAM | Intel Core Ultra 7 255H, 24 GB |
| Studio Python | 3.14.10 |
| Splat env `tools/splat-env` | Python 3.10, torch 2.7.1+cu128, gsplat 1.5.3 **compiled from source**, scipy, lpips 0.1.4, torchvision 0.22.1, pytest, psutil |
| COLMAP | 4.2.1 CUDA (ALIKED + LightGlue through ONNX; needs CUDA 12.8 and cuDNN DLLs on PATH) |

The repository's pinned splat environment (torch 2.4.1 / cu124) cannot run on this GPU (no sm_120 support). It is kept
at `tools/splat-env-old`. This departs from `AGENTS.md` ("preserve the gsplat environment") and means results are not
comparable bit for bit with the team's RTX 4050. GPU training was verified with real forward, backward, optimiser and
densification steps.

## 3. Hardware incidents

| When | What Windows recorded | Running |
|---|---|---|
| 29 Nov ~00:45 | Fatal hardware error (WHEA 1, firmware record), no blue screen | GPU training + CPU preprocessing |
| 29 Nov ~02:29 | Fatal hardware error again, blue screen `0x20001 HYPERVISOR_ERROR`, dump `C:\Windows\Minidump\112926-17390-01.dmp` | GPU training only, memory up to 7.7 of 8 GB |

GPU temperature stayed at or below 71 °C. The log also holds 11 earlier resets during sleep or shutdown transitions
since 8 October, before any of this work. **Cause unknown; the laptop's hardware has not been tested.** Run HP's
diagnostics (F2 at power-on, including the memory test), update BIOS and drivers, and keep the dump for HP support.

Mitigations used: checkpoint/resume (kill test passed), one heavy job at a time, and a watchdog (stop above 80 °C or
7.0 GB of GPU memory). The watchdog was first set to 6.0 GB; it was raised after it stopped a healthy run whose own
peak was 4.4 GB.

## 4. Input inventory

Six zips, two iPhone 17 Pro LiDAR sessions of one lab (about 170 m² of floor), 25 November 2026. Hashes are in the state
file. The files contain GPS coordinates; they are excluded from Git and were never uploaded.

| Content | Pass 1 | Pass 2 |
|---|---|---|
| Keyframes | 1,501 | 1,599 |
| Photos | 1024×768 JPEG | 1024×768 JPEG |
| Depth | measured LiDAR 256×192 + confidence | same |
| Extra | ARKit anchor updates, 30 Hz track, IMU | same |
| Mesh export | `gltf1.zip` | `gltf 2.zip` |

`images N.zip` contains everything in `raw data N.zip` (byte-identical) plus the tracking logs. There is no measured
physical scale reference.

## 5. Capture quality findings

- Photos were exported at 1024×768 although the sensor stream was 1920×1440. This limits recoverable detail.
- Dim room: median ISO 2000 (up to 3200), exposure about 1 ms.
- About 64 % of depth pixels are high-confidence; dark chairs and monitors often have none.
- The mesh used for walking and navigation already has holes and a melted desk (earlier forensic report; not changed here).

## 6. Failure mechanisms and fixes

| # | Finding | Evidence | Change | Protection |
|---|---|---|---|---|
| 1 | ARKit's final anchor poses (`anchor_updates/`) were never read | revisit LiDAR within 5 cm 74.9 → 78.3 % with them | `PolycamExport.anchor_poses` (`src/namma/capture/polycam_raw.py`) | `tests/test_polycam_raw.py` |
| 2 | 20–50 cm drift between and within passes | top-down overlay; cross-pass agreement 63 % | LiDAR-metric loop closure (`src/namma/capture/loop_closure.py`), bundle adjustment (`multipass.py`) | `tests/test_loop_closure.py` |
| 3 | Photo-only global SfM bends this lab (repeated desks) | LiDAR agreement 33 % | rejected; look-alike pairs are filtered against ARKit | same test (false closures) |
| 4 | `requirements-splat.txt` lacked scipy (large scans crash) | import in `train_splat.py` | added | – |
| 5 | Trainer page-locked every photo (6.7 GB here) | code | only below 4 GB | – |
| 6 | No checkpoint: a reset lost the whole run | two resets | `--checkpoint-every`, resume | GPU kill-and-resume test |
| 7 | SSIM ran 3× slow on a non-contiguous tensor | 23.8 → 8.6 ms, identical values and gradients | `.contiguous()` | bit-for-bit check |
| 8 | Viewer badge showed mesh LOD while the splat was drawn | viewer | badge names the visible layer | checked in browser |
| 9 | Cloud-splat import wrote "MCMC" regardless of the trainer | code | wording fixed (`add_cloud_splat.py`) | – |

Found, not changed: `polycam_poses.refine` puts back any camera that moved more than max(5 cm, 4 × median), which would
discard loop-closure corrections (from reading the code; that route was not used). Studio's own photoreal button still
uses the old route; the new path is the command line below. COLMAP bundle adjustment reported an absurd *mean*
reprojection error (a few degenerate points); camera agreement was validated separately.

## 7. Results

Split frozen before matching: 2,860 training, 120 development, 120 final-test photos in 3-frame clusters over both
passes (`runs/hp_omen/splits.json`, sha256 `c08dabcf…`).

### Camera poses (share of LiDAR agreeing within 5 cm between photos)

| Poses | Revisits | Between passes |
|---|---|---|
| Stored ARKit | 74.9 % | 60.8 % |
| Anchor | 78.3 % | 63.2 % |
| Loop closure (pose graph) | 89.4 % | 89.5 % |
| **+ bundle adjustment (used)** | 88.8 % | 87.6 % |

The pose-graph rows use LiDAR in the solve, so this check is only partly independent; held-out renders decide.

### Controlled experiments (6×6 m area, 555 training photos, 28 development views, 8,000 steps unless noted)

| Arm | PSNR | LPIPS ↓ | Sharpness |
|---|---|---|---|
| stored poses | 15.58 | 0.695 | 0.41 |
| anchor poses | 15.82 | 0.689 | 0.42 |
| pose graph | 17.86 | 0.600 | 0.46 |
| **+ bundle adjustment (base)** | 18.40 | 0.550 | 0.51 |
| densify threshold 1e-4 | 18.28 | 0.542 | 0.52 |
| AbsGS | 18.26 | 0.539 | 0.53 |
| 7 mm start points | 18.28 | 0.523 | 0.55 |
| depth-edge mask | 18.40 | 0.552 | 0.51 (no gain) |
| bilateral appearance | 18.11 | 0.521 | 0.53 |
| **20,000 steps** | 18.19 | **0.454** | **0.61** |

Single seed each; differences of about 0.01 LPIPS are within what noise could explain. The combined-settings check
never finished (second reset).

### Full room

Selected configuration: bundle-adjusted poses of both passes; 2.4 M LiDAR start points (1 cm voxel, subsampled);
gsplat DefaultStrategy, cap 3.2 M; SH degree 1; 80,000 steps at 1024 px; per-photo colour gain/offset and pose
correction; LiDAR depth weight 1.0. Result: 2,558,824 splats (2,040,494 in the SPZ after the 0.02 opacity cut), 76 min,
peak 2.8 GB of tensors in the finishing process (6.4 GB driver total seen during the run), max 69 °C.

SH degree 1 was chosen for memory. The earlier journal reports no visible or scored difference on this lab; it was not
re-measured here. SH-3 attempts at 2.0–2.4 M splats were stopped by the watchdog.

Development views (colour-fitted unless noted):

| | PSNR | LPIPS | PSNR pose-fit | LPIPS pose-fit |
|---|---|---|---|---|
| New, 120 views | 20.17 | 0.508 | 21.27 | 0.497 |
| New, 60 pass-1 views | 20.38 | 0.467 | 21.65 | 0.456 |
| Old "sharp", same 60 (trained on them) | 18.20 | 0.521 | 23.83 | 0.431 |
| Old "joined", same 60 (trained on them) | 18.10 | 0.526 | 23.46 | 0.435 |

On 60 photos that **all** models trained on, pose-fitted: new 23.69 / 0.451, sharp 24.26 / 0.449, joined 23.87 / 0.449 –
about equal.

### Final test (opened once, candidate and protocol frozen first: `runs/hp_omen/final/protocol.json`)

| | PSNR | LPIPS | PSNR pose-fit | LPIPS pose-fit | SSIM pose-fit |
|---|---|---|---|---|---|
| New, 120 unseen views | 20.94 | 0.471 | 21.98 | 0.463 | 0.815 |
| New, 60 pass-1 views | 21.11 | 0.457 | 22.31 | 0.447 | 0.822 |
| Old "joined", same 60 (**trained on them**) | 19.19 | 0.510 | 23.81 | 0.433 | 0.829 |

This set is now used up. Held-out views were placed from their neighbours' pose corrections, not from their pixels.

Why the two columns disagree: the old models' cameras do not agree with their own splats unless refitted, and a
pose-fitted camera can slide onto whichever of several ghost copies it memorised. The walkthrough comparison is
what shows the ghosting, but it is a visual judgement without ground truth.

### Splat statistics (same measures as the forensic report)

| | Splats | Bright haze | Median largest axis | Needles >10:1 | >10 cm off mesh |
|---|---|---|---|---|---|
| Old joined | 3,441,006 | 352,809 (10.3 %) | 20.8 mm | 11.4 % | 14.5 % |
| Old sharp | 2,478,367 | 152,713 (6.2 %) | 28.4 mm | 22.2 % | 22.0 % |
| New full | 2,040,494 | 94,562 (4.6 %) | 32.1 mm | 25.6 % | 21.7 % |

Haze improved; splat size and off-mesh share did not. The mesh comes from pass 1 only and has holes, so distance from
it is not proof of error. Mesh line-up within 5 cm: new 56.2 %, old joined 51.8 %; median 4.3 vs 4.8 cm.

### Viewer

Opens in Studio with no console errors; mesh, navigation grid and manifest hashes verified. SPZ 34 MB (old 59 MB),
splat load 1.0 s (old 3.2 s). Forced-sync draw time on the RTX 5060 at 805×885: median 5.5 ms (old joined 6.0 ms).
**Real frame rate was not measured**: the automated browser pane was hidden and throttled. If you see about 15 fps,
check that your browser uses the NVIDIA GPU.

PLY vs SPZ rendering difference was not measured.

## 8. Outputs (all local, git-ignored; they contain the private capture)

| What | Path |
|---|---|
| Full-precision splat | `runs/hp_omen/full/model_b/room.ply` (266 MB, sha256 `5eddadd7…`) |
| Studio project with SPZ and package | `projects/lab-omen-full-20261129-448fec/` |
| Test-area model | `projects/lab-omen-testarea-20261129-448fec/` |
| Old vs new walkthrough renders | `runs/hp_omen/full/walk/`, `runs/hp_omen/full/walk_sheet0.jpg`, `walk_sheet1.jpg` |
| Camera poses | `runs/hp_omen/poses/ba2_aligned.json` |
| Experiments, logs, metrics | `runs/hp_omen/arms/`, `runs/hp_omen/final/` |

The earlier lab projects are unchanged. The new projects copy the mesh, navigation grid, scale and frame byte for byte.

## 9. Opening the reconstruction

```powershell
cd C:\NammaSpace; python scripts/start_studio.py --port 8780 --projects projects --no-lan
```

Open http://127.0.0.1:8780/ and choose **Lab - full room (loop-closed, both passes)**.

## 10. Reproducing

```powershell
$env:NAMMA_CUDA_DLL_DIRS = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;C:\NammaSpace\tools\splat-env\lib\site-packages\torch\lib"
```

```powershell
python scripts/splat/reconstruct_multipass.py "PASS1_images.zip" "PASS2_images.zip" --work runs/NAME --train
```

Run the same command again after an interruption. Add `--exclude names.txt` to hold photos out. Then score with
`scripts/splat/eval_cameras.py` and package into a copy of a project with `scripts/splat/replace_splat.py` (start
transform: `runs/hp_omen/full/init_T.json`). The delivered model was produced with the session scripts in
`runs/hp_omen/diag/`, which the command repackages; the module reproduced their loop-closure poses to 0.01 cm. The
command has no GPU-memory watchdog.

End-to-end check of the command (555 test-area photos from both passes, 600 training steps): passed. 555/555 photos in
one verified component; 2,803 accepted loop closures; bundle adjustment median reprojection 1.31 px, scale 1.010 to the
pose graph; trainer started and finished. It checks that the path runs, not the quality of a full-length training. The
command's new default training settings (SH 1, 3.2 M cap, checkpoints) were each used in the delivered run but not run
together through this command.

## 11. Regression results

- Python: **565 passed, 20 skipped**. Web: **44 passed, 8 skipped** (no built site).
- Trainer tests that need PyTorch (skipped above): 12 passed, 1 could not run (needs OpenCV and PyTorch together).
- GPU kill-and-resume test: passed.

## 12. Model and feature status

| Status | Items |
|---|---|
| Verified on real data | anchor poses, loop closure, bundle adjustment, ALIKED + LightGlue (COLMAP ONNX, checksum-pinned downloads), LiDAR depth supervision, checkpoint/resume, LPIPS scoring |
| Tried, no gain or rejected | global SfM, depth-edge mask |
| Tried, small gain, not in the final recipe | AbsGS, lower densify threshold, bilateral appearance |
| Not run this session | PromptDA, VGGT, DINOv2, AnchorSplat, AI-INIT, AFE regional restoration, blur-aware training, native-resolution crops (no photo is large enough), block training |
| Not verified | POI search and path planning on this lab (it has no place labels; navigation files are unchanged), PLY vs SPZ difference, viewer frame rate |

## 13. Remaining limits and next steps

1. **Test the laptop's hardware** before more long GPU runs.
2. **Recapture for real detail:** export full-resolution photos, brighter light, slower close passes of racks and desks.
3. More splats (block training or a larger GPU) would address softness; 2 M splats cover 170 m² thinly.
4. Wire this camera solution into Studio's photoreal button.
5. Add place labels if search and navigation are to be demonstrated.
