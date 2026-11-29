# Remaining execution checklist: all work belongs to the receiving session

This consolidates the revised R1–R7 programme. Existing implementations should be
completed and tested, not rewritten or counted as absent. GPU-dependent portions
require actual inference/rendering. CPU engineering should also be done here.

## 1. Recover state and establish the receiving baseline

- [ ] Verify the transfer manifest, bundle prerequisite/head, repository, branch,
  receiving git status and source patch. Preserve both machines' user changes.
- [ ] Read AGENTS.md, the complete current master handoff including section 18,
  PLANS.md, ANTIGRAVITY_REVIEW.md, R2_R4_IMPLEMENTATION.md, FULL_SCENE_AND_AI.md,
  RECONSTRUCTION_GPU_EXECUTION.md and this handoff. Treat older plan entries as
  historical where newer implementation reports supersede them.
- [ ] Inspect the supplied untracked audit reports as unverified leads. Their
  percentages, causal statements and proposed defaults require independent checks.
- [ ] Inspect actual GPU/VRAM, drivers, CUDA, Python, Node, free disk and dependencies.
  Locate originals, independent passes, model weights and public scene inputs.
- [ ] Re-establish Python/Node baselines and genuine GPU smoke tests; record exact
  versions, skip reasons and outputs. Do not edit protected hash fixtures.

## 2. Correspondences and globally consistent cameras (critical path)

- [ ] Resolve the eventual source DISK outcome; preserve failed SIFT/ALIKED trials.
  If unavailable, execute a new explicitly identified full-scene trial.
- [ ] Diagnose disconnected components, weak observations, rejected matches,
  repeated-texture ambiguities and missing spatial/visual revisit connections.
- [ ] Compare SIFT, ALIKED+LightGlue and DISK+LightGlue with equal data/pairs and
  separately controlled feature/resolution budgets. Test sequential, spatial and
  retrieval contributions separately. Improve retrieval only with measured evidence.
- [ ] Obtain a geometrically verified connected graph without dropping failures
  from the denominator or weakening checks; report failure if evidence cannot support it.
- [ ] Execute shared global training BA and validate all-view registration, tracks,
  reprojection, loop closure, camera conventions, gauge and metric/depth consistency.
- [ ] Propagate one selected version of poses/intrinsics/frame/scale to every
  reconstruction, seed, depth, block and trainer path. Validate raw/corrected-image
  mapping rather than inferring it from rigid ICP alignment.
- [ ] Register development observations against frozen training geometry and log
  coverage. Complete native held-out registration. Final observations remain closed.

## 3. Native capture, depth and complete evidence

- [ ] Complete real native-resolution archive-to-Studio-to-checkpoint execution,
  preserving all originals, coordinate-frame groups and original sensor observations.
- [ ] Verify same-frame depth/confidence calibration, RGB transforms, metric units,
  stale-depth exclusion and relocalisation handling on actual device captures.
- [ ] Finish saved-still QA, per-surface coverage/observability guidance, focus and
  exposure policy, tracking/blur metadata and explicit override reporting.
- [ ] Complete resource scheduling for all frames and native crops; verify dense
  modes do not silently override required crop budgets. Record intentional bug fixes.
- [ ] Complete independently overlapping capture splits and evidence coverage,
  reproducible checkpoints and verified placement into the protected model frame.
- [ ] Build/test the native app on Mac/Xcode with an ARKit device if available.
  Otherwise document exact external inputs and continue desktop work.

## 4. Genuine reconstruction baselines and training experiments

- [ ] Locate permitted NammaSpace originals and DrJohnson, Playroom and Mip-NeRF
  360 Kitchen. Record dataset-specific terms, calibration, input hashes and formats.
  Public RGB calibration/seed geometry is not independent measured LiDAR.
- [ ] Reproduce ordinary baselines on the available scenes, including camera tables,
  private float PLY, depth provenance, command/environment and seed inventories.
- [ ] Measure three seeds initially; use five when spread is close to the effect.
  Derive selection thresholds from baseline/regional variance.
- [ ] Run individual changes: MCMC vs DefaultStrategy; dense seed spacing; AbsGS
  rasterizer+strategy coupling/threshold; sparse camera optimisation; opacity/scale
  regularisation; appearance gauge; bilateral appearance; edge-aware measured depth;
  exposure/blur modelling; native-resolution crop schedule and budget.
- [ ] Finish missing dense/depth/blur orchestration. Assess thin structures and depth
  boundaries, not only average loss. Rolling shutter/learned exposure trajectories
  remain experimental extensions where justified by the data.
- [ ] Test combinations only after single-variable evidence. Retain ordinary
  regional refinement when advanced methods do not beat it.
- [ ] Compare original, improved reconstruction and AI-restored configurations with
  identical data, evaluation resolution, splits and controlled budgets.

## 5. AFE detection, evidence retrieval and controller

- [ ] Extend residual/LPIPS localisation with calibrated signals for blur, duplicate
  edges, cross-view colour variance, depth disagreement, floaters, elongated splats,
  colour bias and projected density. Map pixels to splats/regions where required.
- [ ] Retrieve per-region calibrated photos/crops, sensor crops/confidence, visibility,
  projected detail, blur, tracking and independent capture-pass identifiers.
- [ ] Integrate observability and conflicting-evidence checks. Missing evidence
  must cause recapture/pose investigation, not invented detail.
- [ ] Add DINOv2 only if existing localisation proves insufficient, after licence,
  checkpoint, runtime and genuine inference validation.
- [ ] Finish automatic detection -> diagnosis -> at most three bounded trial arms ->
  verification -> outcome/version flow, budgets, cancellation and crash recovery.
- [ ] Calibrate labelled-region detection and rule-controller selection; evaluate
  multi-region interactions. Do not introduce a learned controller without its data gate.

## 6. Regional Gaussian mechanics and efficient frozen context

- [ ] Keep plain frozen tensors and trainable-region-only optimisers. Complete
  region-only DefaultStrategy, split/duplicate/prune, gradient mapping, stable IDs,
  disabled opacity reset and bounded new centres. Never use global MCMC in AFE.
- [ ] Complete evidence-bound regional arms and saved-camera/colour-table handling;
  validate final SH degree, boundary anchors and original measured-depth losses.
- [ ] Implement window projection/crop K and frozen context selection by projected
  3-sigma Gaussian footprint, including occluders and background at any depth.
- [ ] Run full-context vs selected-context equivalence on the prescribed 100 random
  views per scene; failures disable culling. Measure actual time and peak memory.
- [ ] Verify frozen PLY rows exactly and cameras outside the affected region at the
  pixel level. The existing artifact verifier does not prove pixel equivalence.

## 7. Complete independent rejection and experimental controls

- [ ] Collect digest-bound measurements automatically instead of supplying invented
  metrics/review booleans to the report-based acceptance function.
- [ ] Complete measured visibility, independent-pass support, outline/silhouette,
  colour variance, boundary seams, outside-region equality and unsupported-content
  checks. Build a separately validated RGB-only visibility protocol where needed.
- [ ] Run equal-budget original-region refinement, extra-training, density-matched,
  sham-region, 80%-views-removed and degradation-matched controls.
- [ ] Implement the remaining benchmark/final-evaluation orchestration. Keep raw
  and colour-fitted scores separate; use development observations for selection.
- [ ] Freeze candidate/protocol before a once-only final evaluation. A failed final
  set is retired and cannot become tuning feedback. Private selection is not publishing.

## 8. Pretrained components and evidence-constrained restoration

- [ ] Run PromptDA on actual capture data through the integrated pipeline. Compare
  D0, original measured-depth and estimated-prior arms against independent sensor
  evidence; retain original sensor data and report absent model confidence.
- [ ] Run LPIPS evaluation/localisation on genuine registered reconstruction renders,
  not just inference/integration fixtures; calibrate defect thresholds.
- [ ] Resolve VGGT-1B-Commercial access/terms and run bounded genuine diagnostics.
  Predictions remain diagnostics, never automatically authoritative poses.
- [ ] Complete isolated AnchorSplat dependency/code/weight licence audit, pinned
  environments and actual 1x/20x inference. Check count, local/world frame, crop,
  schema, runtime and memory on relevant regional sizes.
- [ ] Run AI-INIT proposals through evidence-only regional optimisation and all
  independent rejection gates. Output remains a proposal until acceptance.
- [ ] Perform the controlled degradation-matched experiment before permanently
  rejecting AnchorSplat. Compare all AI arms against ordinary, extra-budget and
  density controls. Unsupported content may persist after optimisation; test it.

## 9. Overlapping blocks, viewer and delivery

- [ ] Use shared globally verified cameras; finish automatic visibility/sharp-view
  support collection and overlapping-block ownership/reconciliation orchestration.
- [ ] Compare halo sizes and block counts separately against monolithic training;
  measure holes, duplication, thin structures, colour steps and boundary residuals.
- [ ] Compare full PLY, SPZ and browser rendering at identical cameras/resolutions.
  Audit trainer/export/Spark antialias provenance before changing compression flags.
- [ ] Diagnose quality LOD initialisation and benchmark throttling; test adaptive
  budgets, streaming, DPR, antialiasing and rasterizer options separately.
- [ ] Obtain valid foreground RTX and Intel/reference-iGPU runs at 1280x720 and
  1920x1080, reporting load, median/p95 frame time and memory. If an adapter is
  unavailable on the receiving machine, document the missing reference test rather
  than claiming success or requiring implementation to return to the old laptop.
- [ ] Complete Studio refine/status/outcome UI, candidate selection, reversible
  publishing/rollback hookup, safe package selection, fidelity report and provenance.
- [ ] Consolidate routes/defaults only after multi-scene acceptance; preserve legacy
  routes and flag-off behaviour, documenting intentional bug fixes separately.

## 10. Final regression and release gates

- [ ] Run CPU, real GPU integration, golden, privacy, navigation/POI/AR-walk, viewer,
  failure-recovery, multi-region and large-space regressions.
- [ ] Report raw PSNR/SSIM/LPIPS, sharpness, ghosting, geometry/depth/completeness,
  splat statistics, boundary/integrity, SPZ size, timing, growth/export/inference peak
  memory and viewer performance. Use calibrated noise thresholds and exact protocols.
- [ ] Respect the RTX 4050 path's 5.5 GB measured budget and prescribed count/size/
  frame-time gates. Larger GPU capacity does not waive deployment-hardware gates.
- [ ] Preserve mesh/navigation/POIs/frame/scale and original captures; scan packages
  for private evidence. Do not modify protected hashes to pass tests.
- [ ] Update PLANS.md continuously and record phase/experiment artifacts. Final status
  must separate verified, awaiting real validation, experimentally rejected, blocked
  and not implemented. Never mark the programme complete because a runtime is missing.

External prerequisites can remain: original/missing captures, independent passes,
physical scale measurements, publisher permissions, gated checkpoint terms,
Apple hardware and recapture. Identify them exactly and finish every independent
implementation and validation task on the receiving machine.
