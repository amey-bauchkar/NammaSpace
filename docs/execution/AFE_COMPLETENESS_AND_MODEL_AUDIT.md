# AFE completeness and model audit (2026-11-30, HP OMEN, RTX 5060 Laptop 8 GB)

The brief names an RTX 5050; `nvidia-smi` reports an RTX 5060 Laptop GPU. GPU runtime: `tools/splat-env`, torch
2.7.1+cu128, gsplat 1.5.3 built from source; real forward, backward and optimisation steps ran on this GPU today
(repair runs, both checkpoint-resume tests, all trainings below).

## Intended architecture

From `NAMMASPACE_CODEX_MASTER_HANDOFF.md` (sections 5-7): coherent splat -> defect detection -> 3D regions ->
observability -> evidence photos -> classical or AI regional proposal -> two-store optimisation -> independent
verification -> accept or roll back. ALIKED / DISK / LightGlue, PromptDA and VGGT sit upstream (poses, depth), not
inside the regional engine.

## Models

| Model | Role | Source / weights | Dependencies | Genuine inference | Wired into a route | Status |
|---|---|---|---|---|---|---|
| LPIPS (AlexNet) | evaluation, spatial defect maps | `lpips` 0.1.4 + torchvision AlexNet weights in the torch cache | installed | yes, GPU | eval_cameras, repair_region, afe_run | working |
| ALIKED (N16 rot) + LightGlue | learned matching | COLMAP 4.2.1 ONNX models (hash-pinned by COLMAP) | CUDA 12.8 + cuDNN on PATH | yes, GPU (this room: 724 photos) | `namma.capture.multipass` -> reconstruct_multipass.py | working |
| DISK | alternative features | not in COLMAP 4.2.1; Python `lightglue` not installed | - | no | `learned_matching.py` (Python path) unused | not needed: ALIKED path works |
| PromptDA Small (vits) | depth prior (D+ arm) | source `tools/promptda/source` @ 9161547 (Apache-2.0); checkpoint `tools/promptda/weights/model.ckpt`, sha256 = the pinned `SMALL_SHA256` (model card: apache-2.0) | `huggingface_hub`, `termcolor` in `tools/promptda/deps` (installed with your approval; the splat env is unchanged) | yes, GPU: 0.28 s and 0.85 GB per 1008 x 756 photo; 724 room photos, 714 passed the check against confident LiDAR, 10 rejected | opt-in: `scripts/depth/promptda_frames.py` writes a separate prior folder for `train_splat.py --depth-dir` | working; no gain on this room (8k-step test: 21.71 dB / LPIPS 0.458 vs LiDAR 21.81 / 0.457), so measured LiDAR stays the default |
| VGGT-1B-Commercial | pose cross-check | gated Hugging Face repo, licence `vggt-aup-license` | - | no | `scripts/poses/vggt_check.py` | **blocked**: you must sign in to Hugging Face and accept Meta's terms; no login on this machine |
| AnchorSplat 1x / 20x | regional proposals (AI-INIT) | MIT; weights at huggingface.co/de233/AnchorSplat | Linux, Python 3.8, torch 2.1.2 + cu118, spconv, torch-scatter/sparse/cluster/geometric, Pointcept, fused-ssim | no | `scripts/afe/anchorsplat_arm.py` (launcher only) | **blocked**: torch 2.1 / CUDA 11.8 has no kernels for this GPU (Blackwell, sm_120, needs CUDA 12.8+); the stack is documented for Linux only. A port means rebuilding spconv and Pointcept for cu128 on Windows: not attempted |
| DINOv2 | optional defect features | not installed | - | no | none | deferred: LPIPS spatial maps do the detection; no evidence DINOv2 would change a decision |

## AFE components

| Component | Code | Executed for real | In the reconstruction route |
|---|---|---|---|
| Defect detection | `afe/detect.py` (dev-only, photometric or perceptual map) | before: unit tests only | before: no |
| Spatial clustering, tiling | `afe/detect.py`, `afe/regions.py` | unit tests | no |
| Observability | `afe/observability.py` | unit tests | no |
| Two-store regional optimisation | `afe/two_store.py`, `scripts/splat/refine_two_store.py` (fixed density, needs a sealed checkpoint bundle) | earlier sessions on other scenes | no |
| Regional densification | none before; `scripts/splat/repair_region.py` (2026-11-30) | yes, lab desk regions | no |
| Edge / point support, integrity | `afe/edge_support.py`, `point_support.py`, `integrity.py` | unit tests | no |
| Controller / decision | `afe/controller.py`: `decision()` only consumes externally supplied measurements | - | no |
| Versions / rollback | `afe/versions.py` | unit tests | no |
| AnchorSplat / AI-INIT | launcher + proposal path in refine_two_store | no | no |

**Before this work:** partially implemented library + separate scripts, individually tested, never chained, never
called from Studio or a reconstruction command, no measurement collector feeding the controller.

## Added

- `scripts/splat/afe_run.py`: one command, detection (LPIPS on a spread of training photos, half resolution, back-projected
  through rendered depth to 25 cm cells) -> localisation (a cell must be flagged by >= 3 photos and >= half the photos
  that see it) -> regions (<= 2 m, non-overlapping) -> observability (repair_region declines < 20 training / < 8 check
  photos showing the region) -> regional repair (frozen context, LiDAR start points, densification inside the box) ->
  measured gate on held-out check photos (`afe/repair_gate.py`) + byte check that every splat outside the region is
  unchanged -> accept or roll back, `ledger.json`.
- `reconstruct_multipass.py --check DEV.txt --afe` runs it after training.
- Tests: `tests/test_afe_run.py`, `tests/test_repair_gate.py`.

End-to-end results on the room: see FINAL_FULL_DETAIL_QUALITY_REPORT.md.
