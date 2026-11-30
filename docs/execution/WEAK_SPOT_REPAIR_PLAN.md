# Plan: repairing distorted and poorly covered spots

Written 2026-11-29. A plan only: nothing in it has been built or run.

## Goal
Improve spots such as the smeared desks and monitors, without inventing content in the faithful model, and tell the
user what must be rescanned. Follows the AFE rules in `NAMMASPACE_CODEX_MASTER_HANDOFF.md` (sections 5-7) and
`AGENTS.md`: appearance only; mesh, navigation, POIs, scale and frame never change; every version reversible.

Every spot ends in one of three classes:

| Class | Evidence in the photos | Action |
|---|---|---|
| Recoverable | Enough sharp views from different angles | Retrain that region from real photos |
| Not covered enough | Few, blurry or one-sided views | Rescan (preferred) |
| Not covered, rescan impossible | None | Optional "estimated" layer, off by default, labelled |

## What already exists
- `src/namma/afe/detect.py`: groups render-vs-photo errors into 3D regions (0.5-2 m).
- `src/namma/afe/observability.py`: decides whether a surface has enough views (4+ sharp, 2 mm/px, 15 deg, 2 passes).
- `src/namma/afe/two_store.py`, `scripts/splat/refine_two_store.py`: retrain one region, rest of the room frozen.
- `src/namma/afe/edge_support.py`, `integrity.py`, `versions.py`: reject unsupported detail, check frozen splats, roll back.

## Gaps found
1. The full run saved no per-photo camera or colour corrections (no `--camera-table`). Median camera correction was
   8.8 mm and 0.22 deg, so regional training with uncorrected cameras would blur.
2. `refine_two_store.py` needs a run-evidence folder (config, cameras, splits, `training_ba.json`) that
   `reconstruct_multipass.py` does not produce.
3. Regional training keeps the splat count fixed, so it cannot add detail where splats are too few.
4. The splat environment has no OpenCV, which `edge_support.py` and the image metrics need.
5. The old final-test set is used up.

## Steps
Times are rough working estimates, not measurements.

### 0. Safety first (user)
HP hardware diagnostics including the memory test; BIOS and driver updates. No long GPU runs before this.

### 1. Diagnose the two screenshot areas (about half a day, little GPU)
- Show render beside the nearest original photos for each bad desk and monitor.
- Count sharp views and angles per area with `observability.assess_surface`.
- Also compare the packaged SPZ (2.04 M splats) with the trained PLY (2.56 M) there: packaging may be losing detail.
  If so, fix the export first; it costs no training.
- **Gate:** each area gets a class. If none is recoverable, go to step 5.

### 2. Weak-spot map for the whole room (1-2 days)
- Run `detect.regions` on development photos, then `observability` on each region.
- Where no photo looks at a surface, take it from the mesh: those spots have no render error to detect.
- Output: a private list and floor map of "repairable" and "rescan these".
- **Gate:** the known bad desks appear on it; a spot check of 10 regions agrees with what is visible.

### 3. Regional repair from real photos (3-5 days)
- Recover corrections: add `--camera-table` to the multipass command (future runs); for the current model, fit pose and
  colour per photo against the frozen splat.
- Produce the run-evidence folder from the multipass run.
- Add densification limited to the region (own `DefaultStrategy`, no opacity reset, per handoff 7E).
- Try one desk region, cheapest first: more detail (densify) -> blur-aware training -> cleaner depth.
- Control: same splat count, plain training. Repeat one run to measure run-to-run noise.
- **Accept only if** development LPIPS in the region improves by more than that noise, frozen splats are unchanged,
  new edges appear in at least two real photos, and nothing gets worse in neighbouring views. Otherwise revert.

### 4. Roll out and automate (2-3 days)
- Apply to the other recoverable regions, one at a time, within a splat and memory budget.
- One command: train -> detect -> repair -> gate -> package, with a report of repaired, reverted and rescan spots.
- Final check on **fresh photos** (a short new pass), used once. Without it, results are labelled "development only".

### 5. Spots without enough coverage
- **Rescan** from the step 2 list: more light, slow movement, close views from several angles. Needs a way to add a
  third pass; `reconstruct_multipass.py` already accepts several zips but retrains everything.
- **Estimated layer** (only if a rescan is impossible and the competition organisers allow generated content):
  - Candidate: NVIDIA Fixer, listed in the handoff as optional for unobserved regions only. Check its licence text,
    memory need and download source first; ask before downloading.
  - **Not Difix3D+**: the handoff rejects it as non-commercial. This corrects the earlier chat suggestion.
  - Separate file, separate viewer toggle, off by default, never used for measuring or in quality scores.
  - Black monitor screens and any text or equipment: leave as they are rather than invent.

## NPU (Intel AI Boost, detected and reported OK)
- It cannot run the splat training: gsplat is CUDA-only.
- It could run small image models (error scoring, inpainting) through OpenVINO, which is not installed.
- Not used in steps 1-4. Revisit if scoring competes with training for the GPU. Using it would not by itself show
  that the crash risk is lower; the cause of the crashes is unknown.

## Expected outcome and limits
- Likely gains: chair and desk edges, monitor frames, if the photos there are sharp.
- Unlikely: photo-sharp detail from 1024x768, ISO ~2000 photos; clean black glossy screens.
- Possible outcome: step 1 shows the photos are the limit, and the only real fix is a rescan.
- Thresholds in `observability.py` were set for another scene and need calibrating on this lab.

## Progress 2026-11-30: spot repair (step 3) first version
`scripts/splat/repair_region.py` + `src/namma/afe/repair_gate.py`. Boxes are still chosen by hand.
Scores are LPIPS (lower is better) and PSNR on the pixels the box owns, in development photos never trained on.

| Run | Splats in box | Check photos | LPIPS gain | Photos better | PSNR change | Gate |
|---|---|---|---|---|---|---|
| desk 1, heavy (6 mm points), seed 0 | 20k -> 592k | 10 | 0.069 | 90% | -0.19 dB | accept |
| desk 1, heavy, seed 1 | 20k -> 583k | 10 | 0.069 | 90% | -0.35 dB | reject (PSNR) |
| desk 1, light (12 mm, now default) | 20k -> 157k | 10 | 0.042 | 80% | -0.18 dB | accept (close to PSNR limit) |
| desk 2, light, seed 0 | 22k -> 185k | 19 | 0.083 | 100% | +1.03 dB | accept |
| desk 2, light, seed 1 | 22k -> 185k | 19 | 0.083 | 100% | +1.04 dB | accept |
| wall control | - | 3 | - | - | - | declined, too few photos |

- Earlier runs scored whole windows, mostly surroundings; the metric was changed to box pixels after seeing those
  results (thresholds unchanged). So these are development results, not an independent check.
- Not done: a control with enough photos where the gate should reject; fresh-photo check; many boxes in one model;
  automatic box finding. Close-up chairs are still blurry.
- Tests: 566 passed, 20 skipped. GPU: RTX 5060 Laptop, under 2 GB per repair, about 5 minutes each.
- Trial viewer copy (desk 1 heavy): `projects/lab-omen-repairtrial-20261129-448fec`.
