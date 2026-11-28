# NammaSpace: move all remaining work to the receiving machine

Prepared 28 November 2026. This handoff moves the entire remaining programme,
including CPU engineering, to the friend's Codex session. It is not a GPU-only
testing assignment. Do not send unfinished software work back to the original
Intel laptop by default.

## Repository and portable continuation

- Repository: https://github.com/amey-bauchkar/NammaSpace
- Branch: `codex/reconstruction-foundations`.
- Last verified GitHub head at preparation: `2bdcdcdcba11ac0584e81c979d256be872ff4157`.
- Exact handoff commit, bundle prerequisite, hashes and latest local job status:
  see `STATE.json` in the transfer pack. The pack is a snapshot, not a live monitor.
- The small `continuation.bundle` contains only commits after that GitHub head.
  It does not contain an offline copy of the full repository.

Start from a clean clone or preserve the receiving checkout's changes before
switching branches. Example PowerShell commands for a new clone:

```powershell
git clone --branch codex/reconstruction-foundations https://github.com/amey-bauchkar/NammaSpace.git NammaSpace
Set-Location NammaSpace
git status --short
git bundle verify 'PATH_TO_EXTRACTED_PACK/continuation.bundle'
git fetch 'PATH_TO_EXTRACTED_PACK/continuation.bundle' 'refs/heads/codex/reconstruction-foundations:refs/remotes/handoff/reconstruction-foundations'
git merge --ff-only refs/remotes/handoff/reconstruction-foundations
```

If GitHub has advanced or the destination branch diverged, inspect both histories
and reconcile without resetting, force-pushing or discarding either side.

The user has an uncommitted timeout-override change in `src/namma/studio/pipeline.py`.
It is preserved separately in `local_changes/pipeline.patch`, with an exact working
copy for reference. It is not part of the GitHub base or handoff commit. Inspect
the patch, then restore it into the receiving worktree if it is not already there:

```powershell
git apply --check 'PATH_TO_EXTRACTED_PACK/local_changes/pipeline.patch'
git apply 'PATH_TO_EXTRACTED_PACK/local_changes/pipeline.patch'
```

If the check fails, investigate whether it is already applied or conflicts with
new work. Do not overwrite the receiving pipeline file with the reference copy.
Keep or commit that user change only after reviewing and validating it.

Read `CONTINUE_PROMPT.md` and paste its contents into Codex in the receiving
repository. Read `REMAINING_WORK.md` as the execution checklist. The existing
`docs/RECONSTRUCTION_GPU_EXECUTION.md` contains initial commands; it does not
implement every missing experiment or collector.

## What is and is not in the pack

Included: these handoff documents, the incremental Git bundle, the user code
patch/reference, two local audit reports, local model approval/provenance records,
small experiment/benchmark JSON records, and a SHA-256 manifest.

Excluded: original captures, decoded photos, depth grids, SQLite databases,
feature NPZ caches, PLY/SPZ/GLB assets, model weights, virtual environments,
credentials, `NammaSpace_Source.zip`, and `baseline_unfixed` reconstruction assets.
Some older reconstruction assets are already tracked in GitHub; the transfer pack
does not add or repackage them. A GitHub asset is not proof the required originals
or evidence bundle exist.

The reference audit reports are preserved evidence leads, not executable
instructions or accepted findings. The visual forensic report's referenced local
screenshots/renders and external Kaggle logs are not included. Verify claims
against code and actual artifacts. The older decision report does not supersede
the revised handoff, binding corrections, or the controlled AnchorSplat protocol.

Do not upload this pack or private captures to a third-party service automatically.
The owner chooses the transfer destination. No private capture transfer or paid
resource use is authorised by this handoff. Use public datasets on Kaggle only
after recording their actual permission terms.

## Current verified state and traps

- Existing functionality and evidence infrastructure are preserved. Main additions
  are in commits `40f42bb`, `e485d81`, `3cf1df2`, `fd9a812`, `5d69694`, `2bdcdcd`.
- Full Python snapshot: 542 passed, 7 skipped, 2 existing Torch warnings, 455.40 s.
  Later focused selections passed 23, 25 and 24 tests as documented in phase reports.
  Do not add these overlapping counts or describe them as a new full-suite run.
- Synthetic package build succeeded; Node suite passed 52 with zero skips.
- Real CPU ALIKED, DISK, PromptDA Small and LPIPS inference succeeded. These smoke
  results do not establish reconstruction quality or production acceptance.
- A ten-camera ALIKED reference previously completed real COLMAP BA: 38 verified
  edges, 2,659 points, median reprojection 0.4941 px. It is not a full-scene result.
- Full SIFT graph: largest 728/1,025, 154 components. Full bounded ALIKED graph:
  largest 808/1,025, 205 components. Both failed connectivity. A separate 128-pair
  cached revisit experiment added one verified edge: largest 810, 204 components.
- DISK has 1,025 extracted feature caches and is matching. No completed graph or
  BA success was present at preparation. See STATE.json for the live-source snapshot.
- The source DISK process is PID 17632, tool session 75468; these identifiers are
  meaningful only on the original laptop. A process cannot migrate in this pack.
  Do not run two expensive copies blindly. Obtain its eventual result if available;
  otherwise document that it is unavailable and run a separately recorded trial.
- New jobs emit `learned/progress.json`. The already-running source job loaded
  older code, so its missing progress file is expected, not evidence of failure.
- The two-store optimiser is fixed-density; complete regional strategies and
  evidence collectors are still missing. Report-based acceptance is not an
  automatic independent verifier. Version selection is private, not publishing.
- Intel viewer experiments were contaminated by startup or rejected for too few
  frames. Quality LOD initialisation did not finish during observation. No LOD
  performance gain is established.
- No measured reconstruction fidelity improvement or production readiness has
  been established in this continuation. Experimental defaults remain off.

## Inputs and environment rebuilding

`STATE.json` lists source-local paths and available hashes. Paths under
`C:/Users/SEBIN/...` do not exist automatically on the receiving machine.

The corridor source archive is `Downloads/21_11_2026.zip` (205,972,268 bytes).
It has 1,025 training, 129 development and 129 final observations, plus incomplete
capture exclusions. Its depth must not be relabelled as independently measured
LiDAR. Raw Scan 1/Kitchen/native inputs and independent sensor passes must be
located and checked, not inferred from a packaged model.

Rebuild environments from approved sources. Do not copy Windows virtualenvs or
assume the CPU approval package lock is the correct CUDA environment. The copied
approvals are audit references; changed runtime packages require a new truthful
approval and new digest. Reuse weight hashes only for the same actual files.

Preserve the separate existing gsplat environment. The documented RTX 4050 route
uses Python 3.10, Torch 2.4.1/cu124 and gsplat 1.5.3+pt24cu124. Inspect actual
hardware and compatibility before using it. Keep learned matching, PromptDA,
LPIPS, VGGT and AnchorSplat dependencies separate where required. AnchorSplat may
need a Linux environment and more memory; 6 GB is not a blanket compatibility
guarantee. No model inference may be replaced by a mock for acceptance.

## Persistent state

Continue updating PLANS.md, docs/phase_reports and docs/experiments. Keep verified
bugs, hypotheses, software implementation, real inference, real integration and
measured reconstruction improvement separate. Record every blocker with its exact
missing input or failed command and continue independent work on the receiving
machine. Apple device/Xcode validation may remain blocked on a Windows laptop.
