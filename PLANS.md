# Fidelity programme execution

## Studio photoreal recovery for unsupported depth confidence — 30 November 2026

The strict depth reader still rejects unfamiliar confidence values. Studio can
recover from this by matching photographed features to the imported mesh.
When multiple views agree, training uses fixed points on that mesh and leaves
the supplied depth out. The 698-photo recovery completed on the RTX 4050 and
added a versioned splat to the walkthrough. Checked 16 protected file hashes,
passed 62 focused Python tests with zero skips, and verified both appearance
modes in Edge. See [the recovery report](docs/phase_reports/PHOTO_DEPTH_CONFIDENCE_RECOVERY.md).

## Studio phone capture QR fix — 30 November 2026

The HTTPS phone listener serves the capture page's theme stylesheets again.
Inactive capture panels stay hidden even when the shared CSS cannot load.
On Windows with an Intel Core i7-13620H and RTX 4050 Laptop GPU, 17 Python
integration tests, 10 Node capture tests and 3 mobile viewport browser checks
passed with zero automated skips. A physical phone and its Wi-Fi path were
unavailable for verification. See [the phone capture QR report](docs/phase_reports/PHONE_CAPTURE_QR.md).

## Execution ownership transferred — 28 November 2026

The user now wants ALL remaining implementation and validation on the friend's
machine, including tasks that could run on this Intel laptop. Use
docs/handoff/START_HERE.md, CONTINUE_PROMPT.md and REMAINING_WORK.md plus the
portable pack's STATE.json/manifest. This is not a GPU-only handoff. Existing
private captures, local source changes and in-progress experiments are preserved;
the pack does not authorise their external upload. The original DISK process is
left running and cannot migrate; obtain its eventual output or record a distinct
replacement trial on the receiving machine. Do not restart completed milestones.

## Active continuation — full-scene evidence and regional AI

Read docs/phase_reports/FULL_SCENE_AND_AI.md before resuming. Chrome work is
cancelled. Use repository documentation exclusively for this task.

Full training-partition SIFT and bounded ALIKED correspondence runs completed.
Both graph checks failed. The full-scene DISK retry is running from
tools/learned-matching/env with process handle recorded in this chat; inspect
the actual process or database before restarting.
Private experiment folders are under the system temporary directory:
namma-fullscene-lwwflbb3.nmt (SIFT),
namma-fullscene-learned-djk0wbcy.vcz (ALIKED),
namma-fullscene-disk-4g34p1f2.oyb (DISK).
Each reference folder contains raw source hashes and full image/pair inventories.
Do not remove these artifacts. The first two diagnostics.json files record
component members and rejection reasons. No complete-scene BA success exists.

PromptDA Small and LPIPS actual CPU inference succeeded. Estimated PromptDA
depth and original sensor observations are separate. Model sources, revisions,
hashes and commands are recorded in the current phase report and ignored local
approval files. Native PromptDA execution is opt-in via native_promptda.

New experimental code covers RGB benchmark preparation/CUDA ablations,
two-store fixed-density regional optimisation and proposal initialisation,
residual-based localisation, report-based acceptance, private rollback,
overlap ownership candidates, and strict AnchorSplat/VGGT launchers.
Source code is present but GPU-dependent paths remain unvalidated. Complete
measurement collectors and automatic publishing integration remain open.

Validation: full Python suite passed 542 tests, skipped 7, with two existing
Torch warnings (455.40 s). Later regional/block selection passed 22 tests.
The synthetic package build passed and Node passed 52 tests, zero skips.
PromptDA passed real CPU inference again with pinned packages/source; measured
sensor/prior provenance is now retained inside checkpoints. Regional integrity
is independently checked by reopening PLY artifacts. Opt-in measured-depth
regional loss is unit-tested, still awaiting CUDA. The viewer benchmark now
uses the budget controller and waits for splat/LOD initialisation; actual Intel
runs exposed startup contamination and a subsequent invalid throttled run.
No adaptive performance improvement is established. See the phase report.

Validated continuation commit: e485d81. Follow-up cached-descriptor revisit
matching actually verified one additional edge (808 -> 810 cameras in the
largest component); full connectivity still fails. Original DB preserved.
LPIPS scoring now writes development defect maps, exercised with genuine
inference on synthetic inputs (integration only). Development/final acceptance
stages are separate; development iteration does not touch final observations.
Follow-up targeted evidence/observability/registration tests passed 23.

Follow-up commit: 3cf1df2. Additional regional extent safeguards and strict
overlap support counts are implemented; focused regional/block/native tests
passed 25. Experimental limits remain explicit and default flags remain off.

Latest safeguard commit: fd9a812. Official public archive metadata was checked
without downloading RGB; no README/licence/terms filenames were present in the
two central directories, so photo permission remains unresolved. Viewer
reproduction instructions include foreground and feature-state validation.

Prioritise completing the DISK run (1025/1025 features extracted; pair matching
started, PID 17632), then record geometric verification and graph diagnostics. Existing
private paths above must be retained. The next GPU session should follow
docs/RECONSTRUCTION_GPU_EXECUTION.md for exact commands and required inputs.
Full AFE orchestration, complete evidence collectors, regional densification,
pixel-equivalence/seam gates and controlled restoration experiments remain open.
Preserve the pre-existing pipeline.py change.

Future learned jobs now emit atomic progress.json records for feature and pair
counts, flushing the match stream at checkpoints. A genuine ALIKED two-image /
one-pair CPU smoke passed after this instrumentation. The already-running DISK
process loaded the older function and will not produce those new progress
records; monitor its liveness/matches file and final outputs instead. Do not
restart it just because progress.json is absent.

## Implementation continuation — 28 November 2026

Current work adds functional learned extraction/matching and COLMAP raw import,
visual retrieval, verified graph connectivity, native Studio private training,
AbsGS/depth-edge/bilateral/blur flags, depth-tested camera assignment and
opt-in in-memory viewer LoD. Full integration evidence and remaining limitations
are in docs/phase_reports/R2_R4_IMPLEMENTATION.md.

Real ALIKED and DISK + LightGlue CPU inference passed. Weights downloaded only
from upstream public URLs into ignored tools/learned-matching. The CPU venv uses
read-only system Torch and installs Kornia 0.8.2/kornia_rs 0.2.0 in that venv.
The Studio and gsplat packages were not modified. Source revision and weight
digests are checked during inference. Full package lock lives in approval.json.

Real corridor learned BA on ten selected training cameras completed, 38 verified
edges, connected graph, 2659 points, median reprojection 0.4941 px. No independent
fidelity improvement established. Full-scene and native evaluation are pending.

Python full snapshot 521 passed / 7 skipped. Later focused tests additionally
cover raw import, bilateral/blur training, AbsGS coupling, occlusion and grid
gradients. Node 51 passed. Final regression verification is pending below.

Next executable tasks: exercise a native real archive through the Studio worker,
wire measured camera visibility and overlap ownership into the complete block
job, calibrate learned retrieval on independent passes, and execute CUDA
training ablations. GPU validation requires the pinned splat runtime and an
NVIDIA machine. Real iOS capture requires Xcode and an ARKit device.
R7 remains gated by incomplete global baseline, verification and dataset evidence.

Current status by requirement: learned inference implemented and CPU-smoked;
COLMAP integration implemented and small-window real-data tested; native private
job implemented with synthetic preparation tests, awaiting device/GPU; training
controls CPU-tested with mocked rasterization; block visibility primitive tested,
full overlap orchestration open; viewer LoD controller unit-tested, live GPU
behaviour open; advanced AI/AFE/restoration not implemented.

Follow-up validation: real ALIKED corridor BA produced a connected 38-edge
training graph from 45 proposals. DISK inference also passed. The pinned source
is 5a650c444718caffc2669dc0094cde908f42dd73. Both model families' weights are
recorded in THIRD_PARTY_NOTICES.md. Native worker integrity/archive orchestration
test passed with mocked BA/training. Block visibility is wired into the existing
block trainer through block_visibility, and block_freeze_cameras retains shared
poses. Both default false. Boundary reconciliation remains experimental work.

Final regression snapshot in this continuation: 527 Python passed, 7 skipped,
two existing PyTorch warnings, 219.14 seconds. The newer native-worker
orchestration test passed independently. Latest focused native/block/control
selection passed 18 tests. Updated BA/registration selection passed four.
Node passed 51 tests with zero skips. GPU rasterization, native capture quality,
block seam equivalence and live adaptive LoD performance remain unverified.

## Active roadmap — 28 November 2026

The master specification's reconstruction-foundations revision supersedes the
historical phase order below. Preserve the P0/P1 commits and their tests.
Current branch codex/reconstruction-foundations derives from 71ab51c.

| Milestone | Prerequisites | Completion evidence | Current state |
|---|---|---|---|
| R1 native capture/evidence | P0/P1 checkpoints | Studio consumes full-resolution images, calibrated same-frame depth and all frame groups; crop budget and device gate verified | Offline preparation and optional iOS gate implemented; integration/device tests open |
| R2 learned correspondences | R1 split and provenance | Approved pinned ALIKED/DISK + LightGlue, geometric verification, cross-pass graph and SIFT comparison | Source/licence audit started; optional spatial pair proposals implemented; learned inference open |
| R3 global training poses | R2 verified loop edges | All routes use versioned shared metric cameras; frozen independent registration and scale/loop checks | Sequential BA exists; loop proposal integration added; no real loop-closed quality claim |
| R4 single-variable training trials | R1/R3 and baseline seed spread | Separate dense/default/absgrad/sparse/appearance/depth/blur/crop outcomes and memory peaks | GPU/data gates outstanding |
| R5 visibility/overlap blocks | R3/R4 baseline | Shared poses, occlusion assignment, overlap ownership and monolith seam comparison | Open |
| R6 viewer LOD and independent evaluation | R4/R5 models | Same-camera PLY/SPZ/browser errors, adaptive budgets, iGPU/RTX frame-time and load benchmarks | Raw scoring implemented; LOD and complete acceptance open |
| R7 optional AI/AFE | Reproducible R1–R6 evidence | Degradation-matched and controlled regional trials with full rejection/rollback gates | Experimental, disabled |

Next executable task: complete R1 native Studio orchestration in an isolated
opt-in route, with resource guards and per-coordinate-frame evidence. In
parallel with that development, finish R2 extractor/checkpoint licence pinning
and COLMAP database import plus geometric verification. Never mark model matches
as verified merely because a learned matcher gave high confidence.

This iteration added src/namma/evidence/pairs.py and --loop-candidates in
training_ba.py. It proposes bounded spatial revisits solely from supplied
training priors. COLMAP's existing matches_importer verifies the candidate pairs.
It cannot retrieve drifted loops outside its radius. Defaults preserve the
sequential baseline. Test run: pair proposal and real COLMAP/training integration
tests, 4 passed, two existing PyTorch warnings. No weights downloaded or production
trainer defaults changed. docs/ANTIGRAVITY_REVIEW.md records claim corrections,
primary-source links and the single-variable experiment matrix.

Audit interpretation: corrected-image BA poses need verified raw camera
propagation; global ICP yaw does not isolate relative drift; source preservation
and training consumption are separate checks. Performance percentages and
hardware estimates await reproduction. PromptDA, VGGT, AFE and AnchorSplat
keep their experimental gates. A failed dependency licence check blocks a
specific configuration and is recorded for alternatives.

## Historical execution record

Base 79cca81 on codex-handoff. Programme specification in NAMMASPACE_CODEX_MASTER_HANDOFF.md, amended by the user's binding corrections.

| Phase | Dependency and exit | State |
|---|---|---|
| P0 | Camera rows, private PLY, honest fit, unchanged SPZ | Photo and Polycam checkpoints implemented and tested |
| P1 | P0; manifests, splits, evaluator, private publishing, three complete scenes | Evidence tools exercised on Kitchen; three-scene exit open |
| P2 | P1; S1 readiness, S2 baselines, S3 seed spread | RTX 4050 verified; Kitchen window scored across three seeds |
| P2a | Independent; pinned licences, genuine AI inference and resource measurements | AnchorSplat weights verified; runtime and dependency audit open |
| P3 | Independent; saved-still QA, coverage, native depth ingest, device A/B | Private Studio native training verified on synthetic capture; device A/B open |
| X2/X3/X5/X6 and P4 | S3; recipe, BA, export, depth experiments and parity | Pending |
| P5 | P1/S3; two-store, context equivalence, controls, rejection and one-shot evaluation | Regional training and controls exercised; real-scene equivalence and acceptance open |
| P6 | P5; localisation, observability, rollback, multi-region | Pending |
| P7 | P5/P6; Studio, export, viewer benchmarks, large spaces | Pending |

Node baseline: node --test web/tests/*.test.js on v25.6.1: 42 passed, 8 skipped, 0 failed.
Known local input: Downloads/21_11_2026.zip exists. No transfer authorised.

Implementation checkpoint: photo and Polycam evidence routes, trainer sidecars and
stable IDs, manifest verification, publication guard, raw regional PSNR/SSIM,
time-block preparation for raw ARKit/LiDAR, corridor QA and the same-frame native
depth correction are implemented. The split-aware preparation currently requires a
fresh work directory, explicit reserved_splits path, and holdout_every=0. It does
not establish independent BA or final-test registration. Legacy pose solutions
are ineligible for fidelity evaluation. See docs/HANDOFF_DEVIATIONS.md.

Tests: initial Python collection failed in 5 modules. After collection repair
496 passed, 7 skipped, one failed in a mock rasterizer missing radii. Fixture
corrected. Golden SPZ comparison passed independently. Raw metric test passed.
QA execution results and command in docs/experiments/corridor-capture-qa.md.
Apple toolchain and CUDA runtime unavailable. Native depth change awaits device
verification. No pretrained inference, performance or restoration claims.

Next executable work: integrate split reservation before BA, register held-out
observations with a frozen model, finish input provenance for photo captures,
and verify full capture-to-checkpoint integration. P3 saved-still gating,
native archive ingestion and observability are pending. P2a licences and weight
hashes unverified. P5–P7 feature work and hardware experiments remain open.

Latest regression snapshot: 510 Python passed, 7 skipped (304.22 s).
Three subsequently added tests independently passed (native training, raw
metrics and the SPZ golden). Built the synthetic site locally; all 50 Node
tests then passed with zero skips. On Windows set OMP_NUM_THREADS=2 and
MKL_NUM_THREADS=2 for the mocked CPU trainer. See P3 report for the new native
CLI and saved-still switch. Photo checkpoints now inventory original and
training files, and record the trainer hash and git revision.

P1 progress on codex/fidelity-p1: train-only Polycam BA, optional native
training BA, fixed-reference development registration, private Gaussian
baseline runner, raw development rendering, exclusive final-registration claim.
See docs/phase_reports/P1.md and docs/experiments/corridor-training-ba.md.
Real CPU COLMAP verified a small reference and the synthetic held-out pose
path. Corridor development coverage was 0/2 on the small reference. The
verified synthetic pipeline uses mock Gaussian rendering and real COLMAP.
Next: add final scoring against the frozen protocol, expand development
overlap diagnostics, and execute the exact pinned GPU baseline on suitable
captures.

P1 follow-up: digest-bound raw development and final-test PSNR/SSIM scoring
is exercised on a synthetic scene using real COLMAP and mocked rasterization.
The raw score report records missing registrations and does not grant acceptance.
CPU observability checks require measured depth, qualified development poses,
four sharp views and sufficient parallax across capture passes. The checks
are standalone. AFE integration and real calibration remain open.

## Handoff to the other Codex

Share these code changes and this plan through an approved repo copy or local
patch. Keep the capture archives at their current authorised locations.

> Continue NammaSpace in the supplied repo. Read AGENTS.md, PLANS.md,
> NAMMASPACE_CODEX_MASTER_HANDOFF.md and docs/phase_reports/P1.md. The supplied
> changes extend branch codex/fidelity-p1, whose prior checkpoint was c2b1b87.
> Verify git status, inspect actual code and preserve local changes.
>
> On the NVIDIA machine, check driver, CUDA, Python and GPU memory. Use
> requirements-splat.txt, Python 3.10, Torch 2.4.1/cu124 and
> gsplat 1.5.3+pt24cu124 in the separate splat environment. Run real CUDA
> training, checkpoint load and development renders. Use the P1 commands and
> then run `py -3.14 scripts/splat/score_registered.py PRIVATE_DEV PRIVATE_RENDERS PRIVATE_SCORES`.
> Use approved local Kitchen, LiDAR room and Scan 1 captures, if available.
> Record missing assets, actual registration coverage, seeds, raw metrics,
> time, peak memory, versions and hashes. Run S2/S3 before comparing recipes
> or enabling any quality feature.
>
> Audit licences for model code, checkpoint and dependencies. Pin and hash
> every approved checkpoint. Use separate environments for incompatible
> models. Validate genuine PromptDA, VGGT-1B-Commercial, DINOv2, LPIPS and
> AnchorSplat 1x/20x on approved local development data. Treat PromptDA as an
> estimated prior and AnchorSplat as a proposal. Run AnchorSplat in a
> separately pinned Linux/CUDA environment if its published dependencies
> cannot run on Windows. Record VRAM, time and failures. Do not install
> dependencies into the existing gsplat environment or send private data
> to cloud services without explicit permission.
>
> Use development observations for tuning. Complete acceptance wiring and
> freeze the candidate, controls and protocol before running the one-shot final
> command. Run the handoff's equal-budget, extra-training and density-matched
> controls, frozen-context equivalence and unsupported-content gates. Collect
> viewer frame times and load times on both reference GPU classes. A CUDA
> smoke result or raw PSNR/SSIM alone is not an acceptance decision.
>
> If a Mac and ARKit LiDAR device are available, build the iOS app with Xcode,
> exercise -NammaSavedStillGate, verify stale depth handling, capture a separate
> evaluation pass and run the native vs Polycam A/B. If the NVIDIA machine
> lacks Apple hardware, report the iOS work as blocked there.
>
> Save phase reports under docs/phase_reports and experiment results under
> docs/experiments. Update PLANS.md with precise results and keep experimental
> features disabled until the required gates pass. Preserve navigation,
> geometry, scale and source captures. No pushes, deployments or data transfer
> without permission.

Hardware/data work for the handoff: real CUDA/gsplat baseline and restoration
comparisons, approved private multi-scene captures, genuine model inference,
target GPU viewer measurements, Xcode and physical ARKit capture validation.
Remaining implementation also includes model orchestration, two-store
optimisation, the full acceptance and rollback path, and Studio integration.
These are engineering tasks as well as validation dependencies.

## RTX workstation readiness (2026-11-28)

Working branch codex/fidelity-p2-readiness, based on c636c3e. The local project
directories include Kitchen, Scan 1 and Scan 2 raw archives; capture eligibility
and independent observation coverage still need checking. Node baseline: 50/50.
Studio Python is available as python; the py launcher failed discovery.
Python baseline command: python -m pytest -q -p no:cacheprovider tests.

Real CUDA probe: tools/splat-env/Scripts/python.exe scripts/splat/probe_regional_cuda.py.
RTX 4050 Laptop, torch 2.4.1+cu124, gsplat 1.5.3+pt24cu124. An antialiased
64x64 render and Adam update preserved the frozen row exactly, changed the
trainable row and produced a trainable projected absolute gradient sum of
81.47067. This verifies concatenation/autograd only. Next verify DefaultStrategy
statistics and growth on regional rows and establish data coverage before S2.

Follow-up: scripts/splat/regional_strategy.py maps unpacked projected absolute
gradients and radii to regional row indices after backward. The CUDA probe
exercised DefaultStrategy pre/post hooks and forced duplication: one regional
row became two and the frozen position stayed exactly equal. This covers
duplication only, with synthetic parameters. It does not establish scene-level
integrity or equivalence. Sandbox baseline first Studio failure: WinError 10013
connecting to localhost. Full suite rerun with local sockets allowed.

The restricted Python baseline completed with 453 passed, 9 skipped, 62 failed
and 6 setup errors in 318.48 s. Confirmed both localhost denial and excessive
sandbox temporary path length. Unrestricted baseline is running. Kitchen
training-only BA started from the kitchen-sharp raw archive into the ignored
scratch/fidelity/kitchen-ba directory: 231 train, 29 development, 29 reserved.

Real CUDA synthetic window check: 100 deterministic camera translations over
1,000 anisotropic Gaussians; 143–260 rows retained, maximum RGB/alpha absolute
error 0.0. Reproduce with tools/splat-env/Scripts/python.exe
tests/test_regional_window_cuda.py (1 passed). The checkpoint CLI
scripts/splat/check_window_context.py tests 100 distinct training cameras with
stored pose corrections at the saved SH degree. Per-scene evidence pending.
The expanded CUDA strategy probe exercised duplication, splitting and pruning;
regional counts were 2/2/0, with frozen means/scales/quats/opacities equal.

Regression baseline with localhost available: 521 passed, 9 skipped in
469.35 s. This count predates the two new regional CUDA tests. The
fixed-density regional baseline now reads verified checkpoint cameras and
hashed training photos, applies saved pose and colour corrections, supervises
region windows, anchors the inner boundary, and writes a separate unverified
candidate plus replacement ledger. Private candidate serialization checks
all frozen row bytes. Synthetic GPU integration (3 Adam steps, two cameras):
tools/splat-env/Scripts/python.exe tests/test_regional_baseline_cuda.py passed.
Real-scene quality, controls, acceptance, rollback and Studio integration remain open.

C4 density control now accepts an explicit target count within the 2x budget,
splits evenly selected parents along their longest axes, and uses the B0-R
training budget and sampling sequence. The GPU fixture checked target count,
equal step budget, fresh IDs and identical frozen-row digest. Development
rendering can load a digest-bound regional candidate with --edit; raw metrics
retain its model and ledger hashes. Phase evidence: docs/phase_reports/P2.md.

Kitchen attempt 1 extracted all 231 training images (12.09 minutes) but
COLMAP reused two EXIF camera records. The guard rejected this database.
Changed experimental training and registration to explicitly request
ImageReader.single_camera_per_image=1. Fresh run: scratch/fidelity/kitchen-ba-per-image.
Privacy checks now refuse stable-ID checkpoint PLYs even if renamed and known
regional candidate/ledger filenames during publication. Privacy and legacy
package regressions both passed. AnchorSplat source, Pointcept revision and
checkpoint LFS digests recorded in THIRD_PARTY_NOTICES.md.

AnchorSplat 1x/20x verified locally against both pinned SHA-256 hashes.
Unmodified upstream inference imports a GPLv3+ PLY dependency; see notices.
No Linux distribution was listed by wsl --list --quiet. Runtime qualification
and real inference remain open. Added metric defect tiling with frozen context,
disjoint ownership and explicit experimental extents; four CPU tests passed.
The regional trainer can select a planned tile with --defect-bounds and --tile-index.

Native BA references now feed the real gsplat trainer with --measured-depth.
Training uses only hash-checked, same-frame ARKit depth at confidence level 2.
The synthetic archive integration passed on actual COLMAP/CUDA (2 tests passed,
384 splats, 3 steps, 7.3 trainer seconds). See P3 report. Tiled GPU control
test also passed, including private candidate render and unchanged frozen rows.

Studio private native baseline: added opt-in run-page action, coordinate-frame
selection, worker dispatch, status and cancellation. Existing native imports
supply integrity-indexed training members without needing the original ZIP.
Imported synthetic archive through both job subprocesses on real COLMAP/CUDA:
2 passed, 36.92 s. Node regressions: 50 passed. See P3 for activation.

Kitchen corrected run: 231/231 distinct camera records, feature extraction
654.44 s, peak process-tree RSS 8746.4 MiB. Matching started. Studio native
opt-in, coordinate selection and cancellation marker regression passed.
Corrected texture healing and embedded an atlas provenance mask. Four
existing texture regressions and one targeted coplanar-support regression
passed. Full Python regression with CUDA native training started.

Full Python regression with native GPU integration: 528 passed, 11 skipped
(333.95 s). The subsequent texture provenance assertion passed with all four
blendtex tests. Kitchen full training BA returned 231 camera rows, but only
153 had at least three triangulated tracks. COLMAP reported NO_CONVERGENCE at
101 iterations. The guard refused to seal the reference. A training-only
diagnostic rerun on the longest contiguous 26-view supported window is in
scratch/fidelity/kitchen-ba-diagnostic. It cannot qualify the full Kitchen scene.

Added the changed-edge support check. It counts a projected visible edge as
supported only when real photo edges occur within 2 px in two distinct passes.
The synthetic test covers duplicate passes and diagonal distances. Projection,
visibility, and integration with frozen candidate evaluation remain open.

Checkpoint verification now checks manifest version and privacy marker and
requires the complete sealed artifact set. Previously an empty inventory
could verify. Evidence and photo-route regressions: 11 passed.

Kitchen 26-view training diagnostic sealed its reference with 1,979 frozen
points, 1.0778 px median reprojection error and at least 14 tracks per view.
Started a private 1,000-step GPU diagnostic and independent development
registration. The reference builder now also checks minimum track support
after retriangulation in the metric frame.

The real Kitchen 26-view diagnostic trained 2,180 Gaussians in 1,000 steps
(61.4 trainer seconds, 0.25 GiB peak PyTorch allocation) and sealed its
private checkpoint. Started a 200-step B0-R run on a 0.75 m cube at the
componentwise median Gaussian position. Development registration remains in
progress. These timings characterize a diagnostic window only.

Kitchen B0-R completed 200 steps, changing 17 regional rows with two eligible
training views and preserving 2,163 frozen rows. Candidate remains unverified.
First development registration extracted 29 views, but COLMAP shared one new
camera, producing 55 image records with only 27 camera IDs. Registration now
explicitly asks for one camera per image, as training already did. Retrying
on the development split in kitchen-dev-per-image.

Started the Kitchen extra-training control at 400 steps from the same parent,
region and seed as the 200-step baseline. The raw scoring CLI now supports
--compare-to with matching development registration, checkpoint, view IDs and
pixel counts. The comparison JSON binds both score reports by hash. Raw metric
tests: 2 passed. The comparison reports diagnostics only.

Frozen reference registration now also verifies that every original camera's
intrinsics are unchanged. Real COLMAP targeted suite: 2 passed, 1 skipped.

Kitchen 400-step control completed. Its parent checkpoint and frozen-row
digest match the 200-step run. Started training seeds 1 and 2 at 1,000
steps each on the same 26-view reference for a diagnostic variance estimate
once development registration completes.

All three 26-view Kitchen training seeds sealed and passed checkpoint
verification. Each produced 2,180 splats at 0.25 GiB peak allocated GPU
memory. Trainer times for seeds 0, 1 and 2 were 61.4, 42.6 and 40.6 s.
Development registration still gates any quality or variance calculation.

Kitchen development registration completed with 12 of 29 development
images registered. Checked identical frozen intrinsics for all 26 reference
cameras against the output. Started raw scoring for seed 0, both regional
training budgets and seeds 1 and 2. 17 unregistered views remain in the report.

Kitchen diagnostic development results are recorded in
docs/experiments/kitchen-development-diagnostic.md. The regional trainer now
enforces the parent scale cap. The regional CUDA regression passed and the
400-step bounded rerun is in progress.

Fixed projected region scoring ran on all three Kitchen seeds and the
bounded 400-step control. Four development views intersected the cube.
Control gain +0.03006 dB versus 0.59931 dB seed range. Added projection
and paired region regression coverage (3 raw scoring tests passed).

Scan 2 initial training window had tracks in 24 of 26 cameras. The reference
guard rejected the two unsupported views. Retrying the contiguous supported
21-view training window, followed by a 1,000-step private diagnostic if BA
passes. X5 now has a development-only SPZ round-trip render option. The CUDA
fixture passed. The Kitchen grade-0 export retained 1,286 of 2,180 Gaussians
and was 18,977 bytes; raw scoring is running. Higher SH degrees and scene
coverage remain open.

Scan 2's supported 21-view window sealed with 481 points, 0.6833 px
median reprojection error and a 1.18517 metric similarity scale. Real CUDA
training used 1,000 steps and produced 530 splats in 37.4 s, at 0.24 GiB peak
allocated GPU memory. Development registration has started. Kitchen degree-zero
SPZ lost 0.01904 dB; degree-three training is in progress. PromptDA Small
upstream checkpoint revision bdc8715134ff95362ffd0402748c6f08071bc1e4,
SHA-256 51b99fef5e3c467f3ccd12f2f4687220e7f1e88f6a07fe21f7a66adffca2af99.
Git clone timed out; trying codeload. Weight CDN reported a connection timeout.

Scan 2 registered zero of 160 development views against the 21-view
training window. The private baseline is reproducible, but this window
has no usable independent coverage and cannot supply quality metrics.
Kitchen's degree-three source scored 13.25479 dB and 0.49797 SSIM across
12 development views. SPZ comparison in progress.

PromptDA Small has a private local CLI, namma.evidence.prompt_depth.
It verifies the pinned checkpoint and native training RGB/depth hashes,
rejects reserved observations, and records estimate provenance separately
from measured depth. Four targeted tests passed across input guards and
raw scoring. GitHub clone and codeload both timed out. The checkpoint CDN
also timed out after retries. Genuine inference and X6 remain pending.

Kitchen degree-three export lost 0.04959 dB and 0.001389 SSIM on development.
An SPZ diagnostic with zero cutoff is running. Raw scoring now processes
256-row strips with a five-row SSIM halo to bound memory for native-resolution
images. The strip-boundary regression passed (5 targeted CPU tests total).
The refreshed regional CUDA integration including SPZ also passed.

Kitchen degree-three no-prune export lost 0.04707 dB relative to PLY.
Default pruning accounts for roughly 0.00252 dB additional loss on this
window. Current settings stay in place pending the real-scene X5 gate.

The private reference trainer exposes an explicit --strategy default for a
matched growth comparison. The default remains MCMC. Kitchen's 3,500-step
default-growth run uses the same 26 training views, seed, calibration, and
evaluation registration as the earlier MCMC run. This isolates growth
strategy; dense seeds and the final-test LPIPS gate of X2 remain separate.

P3 finish review now requires an override reason for low coverage and stores
it in the capture event log. Swift/Xcode and physical device validation are
unavailable here. Kitchen default growth completed training (5,708 splats,
102.7 s, 0.26 GiB); verified the same training reference digest and effective
config apart from strategy and paths. Development scoring is in progress.

Kitchen matched growth scores recorded. Default growth scored 13.22624 dB
and 0.469393 SSIM, versus 13.25479 dB and 0.497970 for MCMC.
Added an opt-in dense native LiDAR seed path. It uses only sealed training
input hashes, preserves the frozen COLMAP model and retains the exact seed
table in the private evidence. CUDA synthetic smoke and checkpoint
verification passed. Targeted CPU tests: 8 passed, 2 skipped.

The local testing-room Studio import contains 201 native frames and measured
ARKit depth. All 159 training-frame records use same-frame pairing with
matching timestamps. Full training-only BA is running. Development
registration now supports native imports through their verified inventory.
It derives the same chronological split as native preparation and reads only
the selected development RGB members. A retained synthetic capture registered
its reserved development frame using real COLMAP. CPU regression: 3 passed,
2 skipped. Native final-test registration remains unavailable.

Native final registration now shares the one-shot claim path. The original
archive and its Studio import use the same integrity-manifest digest in
the claim key. On the synthetic native import, real COLMAP and CUDA tests
registered exactly the designated development and final images and rejected
a second final registration (2 passed in 54.79 s). The real native room's
final split remains reserved. Feature extraction reached 72/159 training
images at last check. Full Python regression is running.

Native registration now binds aligned, high-confidence measured depth grids
to registered observations. The evaluator renders expected depth at the
LiDAR grid resolution and scores visible-pixel median error, coverage, and
2/5 cm agreement over all measured pixels. A 0.05 render alpha threshold
marks predictions as missing and is included in the manifest. Real CUDA
synthetic native final capture through registration, render and scoring:
7 targeted tests passed in 88.88 s. No real final-test split was opened.

The scorer now pools measured-depth coverage and threshold agreement by
pixel count across views, with the per-view median errors still available.
The private paired comparison can compare separate unedited checkpoints
when their training-reference and registration digests match. Five scoring
tests passed. Native room extraction completed and feature matching started.

Added a paired outside-region RGB integrity diagnostic bound to the same
registration and unedited checkpoint render. Kitchen's 400-step edit
failed exact equality. A no-op merge diagnostic will separate serialization
or ordering effects from the learned edit. Full regression and native room
matching were still running.

Python regression snapshot: 533 passed, 12 skipped in 561.79 s. Near-plane
projection and integrity follow-up had five targeted scoring tests pass.
Kitchen no-op serialization reproduced the unchanged render. The learned
400-step edit still fails outside-region equality after correctly clipping
the projection near the camera. Native matching is still running.

The near-clipped no-op comparison also had zero changed outside pixels.
Added an experimental three-sigma support constraint to regional training.
It selects only parent rows contained by the core, bounds their centers
and scales during optimization, and records the constraint. This alone
does not prove pixel integrity because the renderer and camera geometry
can still spread influence. The synthetic CUDA regression passed. The
matched Kitchen 400-step diagnostic is running.

The full native room adjustment returned 159 camera rows, with 148 meeting
the minimum track requirement. Eleven views fell below it, and COLMAP did
not converge. The guard rejected the reference. The training-only matcher
now reuses the existing pose-revisit heuristic alongside temporal neighbors
to seek additional overlap without using reserved views. A fresh 159-view
retry has started in scratch/fidelity/native-room-revisit.

The three-sigma experiment edited two rows and produced zero RGB metric
change inside the projected Kitchen region. Outside-region results are in
the same scored report. Targeted COLMAP and raw archive tests after adding
revisit matching: 12 passed, 1 skipped.

The native revisit planner proposes 810 additional training-only candidates
and reaches all 11 previously weak cameras. Pair geometry and resulting
track support are unverified until the live retry finishes.

Native end-to-end verification after the evaluation updates: 7 passed in
79.88 s with real COLMAP and CUDA. A modified predicted depth member was
rejected before scoring. No real final-test data was extracted.

Kitchen degree-three window culling reproduced RGB and alpha exactly across
100 windows from 26 cameras. This report is ineligible for qualification
because of repeated cameras. The regular CLI still requires 100 distinct
training views. The synthetic CUDA regression passed again.

Regional training now accepts a checkpoint-bound context report. Normal
culling requires a passing report from 100 distinct cameras. For each
actual training window it compares full and culled RGB/alpha before caching
eligible frozen indices, retaining every trainable row. It falls back to
full context if any window exceeds 1e-6 error. Explicit provisional mode
was verified by the CUDA integration. A matched Kitchen diagnostic is
running; it cannot qualify the production path.

Matched Kitchen context training preserved frozen hashes. Forward preflight
matched, but independent optimization yielded differences of up to 2.39e-7
in trainable parameters and one channel level in 135 development pixels.
Culling remains opt-in. A GPU regression verifies that the regular mode
rejects a repeated-camera report. Native retry finished feature extraction
and moved into geometric matching.

Added raw edge F-score at 2 px and luminance Laplacian energy ratio to the
scorer. Six targeted scoring tests passed. The Kitchen parent and contained
edit tied on both detail diagnostics. The native matching database had
recorded 481 of the planned 2,046 candidate pairs at the last check.

Started a matched Kitchen native-resolution crop run via the new
--full-res-crops option. The RGB-only 3,500-step run has the same seed
and frozen reference as the earlier MCMC trial. Native room matching
has processed 984 of 2,046 candidate pairs.

Kitchen degree-three whole-image training scored 0.00440 edge F-score and
0.000978 high-frequency ratio at native evaluation resolution. Resampling
both RGB images to a 1024 px maximum side produced 0.08637 and 0.01314.
The values depend on resolution and cannot be compared across grids as
fidelity improvements. The native crop model has finished training and is
being scored at the original resolution. The production Kitchen package
was copied only into ignored scratch and passed the package hash check.
A headless browser check is in progress.

Local production Kitchen packaging and all ten headless viewer checks passed
on the RTX 4050 (ANGLE/D3D11), including walking, fly mode, reset and the
in-page self-test. Ready state reached in 2.94 s with other jobs running.
This was a functional test, not the visible-window performance gate.
Kitchen full-resolution crop training completed in 189.3 s at 0.26 GiB
peak PyTorch allocation; held-out scores are pending.

Completed Kitchen crop comparison: +0.02370 dB PSNR, −0.011035 SSIM on the
same 12 native-resolution development views. The viewer now waits for an
automatic splat load before timing and reports the actual layer and splat
load time. A failed expected load makes the benchmark invalid. The viewer
test harness accepts explicit viewport dimensions. Fifty Node tests passed.
The two-resolution headless performance probe is in progress.

The native revisit retry supported 154/159 training cameras (previously
148/159). Five cameras still had fewer than three tracks, so the full
reference was correctly rejected. This warrants targeted geometric
recovery or explicit accounting of unusable training inputs, with
development and final splits preserved. The Kitchen headless viewport
matrix completed; all four probes were valid. See the diagnostic report.

Started a third native training-only adjustment that reuses the private
feature/match database after checking the entire training image inventory.
It adds 160 untried pairs for the five weak cameras, matched by pose
proximity and viewing direction, for a total of 2,206. The support gate
and original reserved splits are unchanged. Targeted CPU regression:
9 passed, 2 skipped.

All 160 targeted extra matches were attempted. The full reference still
had 154/159 supported cameras; the extra matches increased track incidence
only from 28,541 to 28,547. A fresh, explicitly development-only diagnostic
excludes the five unresolved cameras, keeps both held-out blocks identical,
records original track counts and source hash, and preserves the per-camera
gate for retained views. The final claim path refuses these diagnostics.
This is not a replacement for the full-view qualification. Native and
COLMAP targeted regressions: 3 passed, 2 skipped.

A candidate-centre diagnostic now checks private candidate and registered
development digests and distinguishes out-of-view centres from missing
measured depth and measured-depth disagreement. A CPU geometry fixture
and the earlier edge-support fixture passed. Kitchen's unconstrained
400-step candidate had all 17 changed centres outside all 12 registered
development frusta, despite visible changes from their footprints. The
current split does not independently support those edited centres.

The development screen binds the edited model, parent and registration
digest across the RGB integrity and point-support reports. It rejected the
Kitchen capped edit for both outside pixels and out-of-view centres. It
does not evaluate the remaining acceptance criteria. A regression proves
that the native exclusion diagnostic refuses the final claim before it
opens a capture or creates claim files. Targeted tests: 9 passed, 1 skipped,
plus the screen test passed.

Integrity scoring now requires the exact region ledger bound to the edit
render. The screen requires the same edit digest in the support report and
score. A substituted larger region is rejected before any scoring. Nine
targeted tests passed; the matching Kitchen score rerun is in progress.
The bound Kitchen rerun produced the same two development rejection reasons.
Native exclusion diagnostic feature extraction reached 137/154 images.

Regional detail reports now measure the RGB step error at projected edit
boundaries relative to the real photo, pooling by affected neighbor pairs.
Seven scorer tests passed, including a uniform brightness shift and a
synthetic seam. The native exclusion diagnostic completed feature
extraction and has moved to matching.
Kitchen measured 0.02654755 parent and 0.02654834 edited normalized
boundary step error, on 21,659 pixel pairs.

The private budget report derives the replacement counts from actual stable
IDs, validates them against the ledger and measures both models with the same
SPZ settings and compressor. The Kitchen capped edit held 17 regional rows
and exported at 18,997 bytes against 18,977 for the parent in the pinned
splat environment. A separate 400-step replay on the RTX 4050 took 151.0 s
with 76,249,600 peak PyTorch allocated bytes and 106,954,752 reserved.
The replay produced a distinct PLY digest, the same export size, and all
17 edited centres again fell outside the registered development frusta.
The measured memory covers the refinement process's PyTorch allocator.
The CUDA fixture verified the resource report and rejected substituted IDs.

The budget replay also failed exact exterior integrity, changing 24,720,631
of 115,779,685 outside pixels. The native exclusion attempt completed
matching and bundle adjustment but retained sufficient tracks for only
152 of its 154 training views. Two newly weak cameras each had two tracks.
The attempt stopped before sealing a reference. A follow-up diagnostic
keeps the earlier candidate pairs between retained cameras in its fresh
matching run. It verifies the prior training images against the capture
and rejects pair lists that include any reserved frames. Extraction is
underway. The native tests passed (2 passed, 1 opt-in CUDA test skipped).

The full Python suite passed with loopback enabled (540 passed, 12 skipped).
The opt-in native CUDA, raw scorer and regional screen suite passed all 12
tests using a short Windows scratch path and the repository's src path.

The registered scorer now supports offline LPIPS 0.1 with the official
AlexNet and calibration weights pinned by SHA-256. The LPIPS, torchvision
and OpenCV wheels live in scratch and share the existing PyTorch runtime.
The protocol samples at most 32 native 128-pixel square patches per view
from inside the projected region. It matched upstream CPU inference within
6e-8 on a synthetic patch. The Kitchen parent scored 0.785403789 and the
capped edit 0.787404860 over the same 192 patches from six views. This
metric is currently available for development. It has yet to be admitted
to a frozen final-test protocol.

[LPIPS source and license](https://github.com/richzhang/PerceptualSimilarity)
and [torchvision AlexNet weights](https://github.com/pytorch/vision/blob/v0.19.1/torchvision/models/alexnet.py)

Kaggle CLI is installed at tools/kaggle-env/Scripts/kaggle.exe. Both the
direct CLI call and retry through the configured Windows proxy timed out
during access-token exchange with api.kaggle.com. A separate Windows HTTP
probe timed out on both Kaggle hosts. No kernel was submitted. Kaggle
remains an option for public inputs when the API is reachable.

The follow-up native reference with retained overlap pairs reached 153/154
training cameras with sufficient geometric support. A targeted retry
reused its matching database and finished with the same one weak camera
at two tracks. Exclusion diagnostics now consume an ordered series of
failed references, verify each against its expected retained training
inventory, and preserve prior pair proposals. A new 153-camera diagnostic
is running locally. The same 21 development and 21 final observations
remain reserved, and the diagnostic cannot claim the final set.

All three native tests passed, including the opt-in CUDA capture-to-final
fixture. For the Kitchen SH3 recipe comparison, rerendering both 3,500-step
checkpoints recorded the same frozen training-reference digest. On 12
development views and 384 matched native patches, MCMC scored 0.767697624
LPIPS and default growth 0.777730856. Default growth also lost 0.02855 dB
PSNR and 0.02858 SSIM. This is one development window; the multi-scene
acceptance gate remains open.

The 153-camera attempt stopped at the track guard: frame 50 had two
tracks after its neighboring weak frame 51 was removed. A final bounded
152-camera diagnostic excluding both newly weak frames is underway.

The 152-camera CPU diagnostic failed because a different camera had two
tracks. Switched to opt-in CUDA SIFT with the same acceptance gate. On the
full 159-camera training block, CUDA feature extraction took 38.1 s and
matching 50.9 s. Bundle adjustment gave 155 views at least three tracks.
The remaining four are consecutive, and a 155-view CUDA development-only
diagnostic is in progress. The final block is still reserved.

Development registration also has an opt-in CUDA mode. The synthetic
fixture verified that it can register a held-out view against the frozen
CPU reference. The measured depth scorer now reports matched-pixel MAE
and RMSE. It only produces deltas for those errors where both renderers
have identical pixel support, and reports coverage and tolerance-rate
deltas on all measured samples. Twelve targeted tests passed, including
CUDA native training and registration.

The initial 155-camera CUDA subset had one weak camera. A targeted retry
added 32 previously untested overlaps for it and sealed all 155 retained
training cameras with 19,675 frozen points and 1.3824 px median
reprojection error. Training has 155 verified same-frame depth grids.
Started independent registration of the 21 development views and a
matched 3,500-step, seed-zero RGB-only and measured-LiDAR comparison.

Development admitted 15/21 cameras. Both arms predicted depth at the
same 468,647 measured pixels. LiDAR at weight 1.0 reduced mean depth
error from 10.45 cm to 3.25 cm and raised 5 cm agreement from 26.73% to
82.24%. RGB-only measured 15.464 dB and 0.60957 LPIPS against LiDAR's
15.404 dB and 0.61367 LPIPS. Weight 0.3 reduced mean depth error to
3.82 cm and reached 76.54% within 5 cm, with 15.471 dB, 0.60936 LPIPS,
and 0.67440 SSIM. Both LiDAR arms improved depth on all 15 views.
Weight 0.3 is the balanced development choice for this room. The
reference omits four weak training views and is ineligible for final
evaluation. Twelve targeted tests passed with one opt-in test skipped
after addition of explicit measured-depth weight validation.

## Main and native fidelity integration (2026-11-28)

Merged GitHub main `026c83e` and local fidelity `046f8a4`. The integrated
paths retain the incoming learned matching and verified-graph checks, native
capture integrity and CUDA SIFT retries, separate measured and estimated
depth provenance, both regional refinement recipes, and the adaptive viewer
with explicit benchmark layer verification.

Python regression: 562 passed, 21 skipped with local loopback and a short
Windows temporary path. Web: 52 passed with zero skips. The RTX 4050 passed
five targeted native tests and both CUDA regional fixtures. The baseline
regional fixture also exercised the incoming full-scene candidate through
frozen-row integrity, budget measurement and development rendering. The
Kitchen viewer passed 10/10 browser checks. The five-second adaptive
photoreal benchmark reported a valid splat layer on the RTX 4050.

Both parent inventories were checked for removed files. The outgoing tree
does not change capture, fixture, project or Git LFS assets. Real final-test
evaluation, on-device iOS validation and unavailable pretrained runtimes
remain open.

## HP Omen GPU reconstruction (2026-11-28/29, branch hp-omen/gpu-fidelity)

Hardware: HP OMEN, RTX 5060 Laptop 8 GB. State and commands: docs/execution/HP_OMEN_EXECUTION_STATE.json.
The gsplat environment was changed: tools/splat-env is now torch 2.7.1+cu128 with gsplat 1.5.3 built from source
(the pinned cu124 build cannot run on this GPU; kept as tools/splat-env-old).

Done: both lab passes solved in one frame (LiDAR agreement within 5 cm between passes 61% -> 89% with loop closure,
bundle adjustment chosen on held-out renders); test-area experiments (18.4 dB / LPIPS 0.550 vs 15.6 / 0.695 with
stored poses; longer training LPIPS 0.454). Final-test photos unopened. Targeted tests: 16 passed; full suite not rerun.

Blocked: two fatal hardware errors (hard resets) during training. No full-room model yet.

## HP Omen update (2026-11-29): full lab reconstructed

Full room trained from both passes (2.56 M splats, 80k steps) and packaged as projects/lab-omen-full-20261129-448fec.
Final test (opened once, 120 views): colour-fitted PSNR 20.94, LPIPS 0.471. Python 565 passed, 20 skipped; web 44
passed, 8 skipped; trainer tests with PyTorch 12 passed, 1 not runnable. Full report:
HP_OMEN_RECONSTRUCTION_AND_FIDELITY_REPORT.md. Blocker: the laptop's hardware is untested after two hard resets.

## mesh_info.json optional for the photoreal view (2026-11-29, branch hp-omen/gpu-fidelity)

Without mesh_info.json the corrected-frame -> GLB transform is estimated from the LiDAR depth and the original GLB
(labelled as estimated in splat.json); the Studio import dialog no longer lists the file. With the file: unchanged.
Targeted tests (splat_lidar, splat, polycam bridge/report/exports): 44 passed, 3 skipped; full suite not run.
Real scan 3d-scan-2026-11-29 (file hidden in memory only, CPU, 92 s incl. both calls): estimate differs from Polycam's
transform by 0.25 degrees and 1.4 cm at the origin. Not run: GPU training end to end, browser check of the dialog.
Limit: a near-symmetric room could be placed turned round. Machine: RTX 5060 Laptop GPU (not used).

### NYC visual validation

The 990-photo NYC archive matches the publisher's undistorted RGB release.
Both local variants use the same public COLMAP camera frame and 960
training views, with 30 development images excluded from training.
The 2,000-step RTX 4050 baseline scored 20.51 dB on eight diagnostic
views. Visual comparison against the corresponding photos showed blur
and distortion around the sofa, hallway shelving and bed. On all 30
development views the 16,000-step bounded-splat run with native-resolution
crops improved mean PSNR from 20.27 to 24.96 dB, improving every view.
Its 691,745-row model exports to a 12.1 MB SPZ with all rows retained.
The hallway and living room look sharper. The sofa corner, sink and
bedding still show blur or ghosting. A denser 24,000-step absgrad pass is
underway for the same comparison. The corrected Kaggle job is queued.
The SPZ loaded all 691,745 splats in three headless Chrome views on the
RTX 4050. The published sparse reference also shows uneven support.
The hardest sofa and bed views each have 244 triangulated observations
and 11 empty cells on a 6 × 4 image grid. The stronger living-room view
has 2,387 observations and no empty cells. This motivates checking
training-only dense stereo support if the denser splat pass leaves gaps.
This public camera reference also includes the development observations,
so these development measurements do not establish final-test quality.

The 24,000-step RTX 4050 run and a separate COLMAP stereo experiment are
in progress. The stereo input contains 13 training views near the sofa
and 20 near the bed. It uses the publisher's camera frame and excludes
all 30 development photos. Stereo depth comes from image matching.
Candidate seed points will be checked against color and depth in at
least three training views before a model comparison. No stereo quality
results or final-test observations have been recorded. The Kaggle retry
was still queued on the latest CLI check.

Six native-resolution development crops improved in both PSNR and SSIM
on the 16,000-step model. The sofa table went from 15.22 to 18.23 dB,
the cushions from 15.76 to 19.54 dB and the headboard from 17.79 to
19.72 dB. Direct visual review still showed a smeared tabletop, missing
cushion texture and missing headboard slats. The sofa COLMAP fusion
returned zero points with the sparse overlap graph omitted. Reprojecting
the filtered stereo depth gave 371,573 samples whose depth and color
agree in at least four training cameras. Distance and voxel filters kept
25,000 new seeds. Their projection occupied 3,592 of 5,184 coarse cells
in the sofa review view when added to observed tracks, up from 171 cells
with tracks alone. Recorded on the RTX 4050. This coverage diagnostic
does not test occlusion or train-view generalization. A 400-step add-on
layer with frozen parent splats is running for the actual visual test.

The 400-step sofa layer finished on the RTX 4050 with 13 training views,
25,000 added rows and all 691,745 parent rows verified byte-identical.
It modestly improved the cushion crop from 19.54 to 19.98 dB. The table
went from 18.23 to 18.18 dB. Visual inspection found a clearer table leg
alongside new speckling and a still-blurred tabletop. Across the 30
development views, mean PSNR moved from 24.9644 to 24.9548 dB. Five
views improved and the worst regression was 0.28 dB. Keep the original
16,000-step export as the current best. A matched add-on experiment is
testing bounded opacity adjustments on splats within 0.075 reconstruction
units of the new points. A separate bed review is awaiting stereo depth.
No final-test checks were run.

Allowing nearby opacity changes recovered a small amount of table detail
and kept the whole-scene 30-view score at 24.9593 dB. The 400-step
surface-aligned variant also used the linked training-only sparse graph.
With 3,769 shared sofa tracks, COLMAP fusion produced 204,191 points.
Depth and color agreement kept 198,683 before voxel and distance
filtering. All 25,000 exported seeds have valid normals. The resulting
sofa candidate kept parent geometry fixed and changed opacity on 23,274
eligible parent splats. The cushion crop improved from 19.54 to 20.45 dB
and from 0.526 to 0.542 SSIM. The table gained 0.06 dB and remained
visibly blurred. Whole-scene mean was 24.9595 dB, with five of 30
development views improved. The original export remains the release
candidate. Against estimated stereo on 13 training views, depth within
5% improved from 73.15% to 76.54% of eligible pixels. This is a training
diagnostic in COLMAP units, with no sensor measurements or independent
depth ground truth. A matched depth-supervised appearance pass is
queued locally. Linked bed fusion on 20 cameras produced 280,447 points
and 25,000 validated seeds with normals. Bed visual comparison is pending.

The first bed layer gained 0.27 dB at the headboard and 0.05 dB on
linens, but 30-view mean fell to 24.9091 dB. The worst affected doorway
view lost 1.27 dB and showed new speckling on the floor and wall.
Review of the original 20 training photos showed many aimed at the
adjacent dresser or floor. Reprojection of 530 training stereo seeds
identified 13 previously unused training photos in the top 20 ranked
views. A visual contact sheet confirmed their headboard coverage. The
new 18-view headboard run uses 11 of those and 5,582 shared sparse
tracks at 1,300 pixels. Seed selection is restricted to the headboard
and its immediate surround in the existing COLMAP frame.

Adding estimated stereo depth at weight 0.25 to the matched sofa pass
increased training depth agreement from 76.54% to 80.36% within 5%.
It lowered 30-view mean PSNR from 24.9595 to 24.9365 dB and lowered the
table crop to 18.10 dB with visible smearing. Do not promote it. The
16,000-step Studio export remains the current best. The 24,000-step
run passed step 8,250 and Kaggle was still queued at the last check.
Hardware was the local RTX 4050. No final-test observations were read.

The Spark preview loaded all 691,745 rows from both PLY and SPZ in
hardware-accelerated headless Chrome on the RTX 4050. Six paired
development views showed 33.51–36.78 dB agreement between the browser
renders. Their visible blur and ghosting recur in both formats. The
SPZ advanced 0.38 COLMAP units on real W input through the doorway,
with no browser exceptions. This was a splat preview navigation check.
A fresh export decoded to finite values with identical decompressed
SPZ content and at most 0.0001221 COLMAP units of axis quantization.
Automated full-row export, six high-resolution crops and six Spark
views are queued for the 24,000-step run as soon as its PLY is ready.

Ranking the table visibility of training photos projected 608 supported
seeds and suggested 12 previously unused views among the top 20. Their
contact sheet shows the strongest views were already used. The added
angles mostly show the table small or near the edge of the frame. This
is a coverage diagnostic. The headboard stereo run has more useful new
training views and remains active. No final-test observations were read.

The 18-view headboard run finished on the RTX 4050. COLMAP fused
455,509 points and 451,474 passed three-view depth and color agreement.
The first depth bounds kept 4,635 oriented seeds. The headboard crop
improved to 20.56 dB and showed previously missing slats. The stereo
strip medians showed the right side was closer, so a local reciprocal
depth fit kept 5,150 oriented seeds across the angled headboard.
At matched 400 steps the refined crop reached 20.84 dB and 0.766 SSIM,
from 19.72 dB and 0.758. The two affected bedroom development views
gained 0.20 and 0.29 dB. The doorway PSNR matched the baseline and the
30-view mean rose from 24.9644 to 24.9808 dB. Visual review shows slats
along more of the rail, with blur and waviness remaining. All 691,745
parent splat positions and geometry fields were preserved, with local
opacity changes on 906 parent rows. The 696,895-row SPZ round-tripped
with finite fields and no filter removals. Hardware-accelerated Chrome
loaded all 696,895 rows from both files in six matched views. The SPZ
advanced 0.37 COLMAP units on W input, with zero browser exceptions.
The six PLY-to-SPZ browser comparisons ranged from 33.51 to 36.78 dB.
This is the current best verified development export. The 24,000-step
run passed 12,250 steps. No final-test evaluations were run.

The denser local run entered native-resolution crop training and passed
14,500 of 24,000 steps. The fixed 12,000-step private Kaggle T4 job
transitioned from queued to running. Its output watcher checks the
downloaded PLY digest and 30-photo development split before rendering
comparisons. For the kitchen, 122 nearby tracked points ranked 24
training photos. Visual review confirmed clear sink and faucet views
from both sides of the counter. The opt-in local stereo pass is running
on 18 selected views with 5,827 shared sparse tracks. Render comparisons
against the verified headboard candidate are queued. No new visual or
final-test results have been recorded for these runs.

The best verified headboard SPZ was also reviewed at 20 synthetic Spark
camera positions across the bedroom, doorway, kitchen and sofa. All 20
frames rendered and all 696,895 splats loaded. The recovered slats stay
visible when moving sideways. The doorway progresses into the bedroom
without new speckling. The tabletop still changes shape under parallax,
and the sink and bedding still lose fine structure. These are development
viewpoint offsets without corresponding source photos. A 30-photo review
of the 24,000-step checkpoint is queued directly against this headboard
candidate in addition to the high-resolution and browser checks.

The sink pass fused 256,811 points on 18 views, of which 249,025 passed
three-view color and depth agreement. The local gate retained 6,723
oriented seeds. A 400-step layer on the verified headboard candidate
preserved parent geometry, with 17,278 nearby parent opacity adjustments.
The sink crop rose from 22.77 to 23.34 dB and 0.749 to 0.784 SSIM. Four
kitchen views gained 0.06–0.16 dB and no development view lost PSNR.
The mean across 30 views rose from 24.9808 to 24.9973 dB. Visual review
shows a clearer sink rim and counter boundary, with a blurred drain.
The 703,618-row SPZ passed finite full-row decode, six paired Chrome
views, forward browser input and 20 synthetic viewpoint renders on
the RTX 4050. This is the current best verified NYC development export.
The denser run passed 17,250 of 24,000 steps. No final-test observations
were opened.

A localized desk pass is underway on the RTX 4050. Starting from 23
tracked points near the desktop, the coverage check ranked 24 training
photos. Visual review excluded views where the desk was behind a wall.
The selected 18 photos share 4,122 sparse tracks. COLMAP stereo and a
400-step local appearance layer will be compared with the 703,618-row
sink and headboard model on the same 30 development views and native
desk crop. The 24,000-step run and private Kaggle T4 worker are active.

The desk pass fused 394,067 stereo points, with 390,475 agreeing in at
least three training views. The local gate kept 5,712 oriented seeds.
A 400-step appearance layer preserved parent geometry and adjusted
1,780 nearby opacities. The desk crop rose from 18.19 to 18.38 dB and
from 0.743 to 0.794 SSIM. The full desk view gained 0.15 dB and the
largest drop across the 30 views was less than 0.001 dB. Whole-scene
mean rose from 24.9973 to 25.0022 dB. Render review shows better desk
edges and cable detail, with soft desktop objects and ghosted bedding.
The 709,330-row PLY and SPZ loaded completely in six paired Chrome
views on the RTX 4050 with no exceptions. This export is the best
verified development candidate so far. No final-test views were read.

Both whole-scene jobs finished. The private Tesla T4 run trained 12,000
steps on 960 photos. Its downloaded PLY passed the SHA-256 and exact
development-split checks. Its 537,899-row SPZ decoded fully, and its
30-view mean was 25.2321 dB. The local 24,000-step RTX 4050 run retained
1,107,354 splats and reached 25.4675 dB. Compared with the 709,330-row
regional model, the dense run improved PSNR on all six native crops.
Its desk crop retained a lower SSIM (0.744 vs 0.794), and direct visual
review found missing headboard slats and a blurred table and sink drain.

Development view DSC02921 exposed a strong hallway haze in the gsplat
render. A near-plane sweep and screen-footprint inspection identified 34
offscreen Gaussians with very large projected footprints. Reducing only
their Gaussian widths to 45% preserved the parent count, centres,
orientations, colors and opacities. The hallway rose from 19.81 to 27.96
dB, with no material regression on the other 29 development views. Mean
PSNR rose to 25.7392 dB. Spark already showed much less haze in the raw
dense export. The corrected SPZ retained 1,107,354 finite rows and passed
seven paired Chrome views, forward input, and 25 synthetic-offset
frames on the RTX 4050. This is the best verified NYC development export.
The scheduled follow-up resumed the refinement by testing the desk,
headboard and a restricted sofa-table layer on this dense parent.
No final-test views were opened.

On the dense parent, three independently evaluated stereo layers
improved the desk, the headboard and the sofa-table crops. Their 5,156
parent-opacity edits were disjoint and their added rows totaled 12,679.
The merged model preserved all other parent parameters. Its 30-view mean
was 25.7555 dB with essentially unchanged performance off the affected
regions. A fourth 400-step kitchen layer on the merge improved the sink
crop from 24.34 to 24.66 dB and SSIM from 0.784 to 0.809. The resulting
1,126,756-row model averaged 25.7680 dB over the 30 development views.
Compared with the previous 709,330-row verified regional model, 26
views improved, with the four drops between 0.001 and 0.872 dB. The
portable 20.6 MB SPZ retained every row and loaded all rows in seven
Chrome views with no exceptions on the RTX 4050. The source evidence
still shows lost sink-drain definition, blur at the sofa table, and
limited fidelity in small desktop items. No final-test views were used.

## Scan 1 joined unattended appearance comparison (2026-11-29)

Implemented the opt-in Studio comparison, private variant packaging for the normal viewer, measured-depth and local image checks, bounded GPU training, checkpoint recovery and baseline retention. The local RTX 4050 completed 24,000 steps on 759 training photos in 1,474 seconds. The 800,000-Gaussian reconstruction lost on all 14 development views. The shipped model scored 18.12 dB in gsplat and 17.79 dB in Studio, versus 14.92 and 15.04 dB for the challenger. A separate regional colour correction gained 0.00019 dB in gsplat. The shipped walkthrough remains active. Independent same-room evaluation and production promotion remain open.

Validation included 566 Python tests passing and 22 skipped in Studio Python, 52 web tests passing, the original walkthrough's 10 browser checks passing, 56 fixed-camera browser renders including a repeat control, and a separate checkpoint recovery regression passing in the existing torch environment. A real CUDA fixture resumed from step 9. Earlier broad-suite runs encountered fixture setup and low-disk failures. The full rerun passed after the temporary photo cache was released. The phase report records capture provenance, protocol changes and hardware.

The six Studio editing and measurement checks passed on a private physical copy of Scan 1. A second real button-to-result run on Scan 2 finished 24,000 steps, rejected the candidate for coverage and local image regressions, and retained its original package. Its 20 development views produced 60 browser renders including a repeated shipped control. Both projects' original package snapshots matched after evaluation. See `docs/phase_reports/SCAN_1_JOINED_APPEARANCE.md`.

The NYC Studio walkthrough now uses a floor normal fitted to training-view COLMAP observations for display orientation. The dominant near-horizontal plane below the cameras had 99,952 inliers at 0.035 reconstruction units. Chrome on the RTX 4050 workstation passed four checks for the transformed floor normal, full splat count, level starting pitch and reset. No final frames were opened for this correction. The SPZ stays in its original reconstruction frame.

## NYC ceiling completion baseline

Confirmed extensive smeared ceiling appearance near a visible light in a private Studio render on the RTX 4050 workstation. In existing training data, 2 of 960 optical axes point upward by at least 25 degrees. This describes camera aim and does not measure ceiling coverage near the frame edges. In a local sparse-point diagnostic using training-view tracks, the largest near-horizontal fit above the capture path had 1,586 inliers within 0.022 model units. Its occupancy grid contained 244 observed cells at 0.08 model units per cell. After a two-cell closing and one-cell exclusion around observed cells, the largest enclosed gap covered six cells. This first geometry-only attempt did not identify support for a broad ceiling patch. Fixture preservation and registered-photo visibility remain untested. Keep the render and inputs private. No final-test observations were opened and no candidate was applied.

## NYC ceiling visibility development audit

A CPU audit on the RTX 4050 workstation found 14 candidate cells in 10 regions, with 293 projections in 129 training photos. Six report checks passed. The best-covered cell included wall or trim pixels across source views. The job abstained on all patches pending full-footprint visibility and fixture masking. GPU inference, viewer comparison, benchmark and final evaluation were skipped. Private reports are under scratch/nyc-ceiling-visibility-v1. See docs/phase_reports/NYC_CEILING_VISIBILITY.md.

## NYC entrance ceiling preview

Installed an opt-in local estimated patch. Three entrance comparisons showed about 39% lower projected-photo error. The fixture and pixels outside the footprint stayed within the one-level render-repeat variation. Three masked-photo trials, four registered-camera controls, three entrance comparisons, four installed-viewer checks and 52 web tests ran on the local RTX 4050 workstation with CPU fitting. Room-wide automation, performance benchmarking, GPU training and final evaluation were skipped. Manual development annotations and the short supported camera path limit transfer. See docs/phase_reports/NYC_CEILING_ESTIMATE.md.

## NYC entrance ceiling revision after walkthrough review

The installed small disk changed 0.19% of the starting viewport at a threshold of 10 levels in any RGB channel. A replacement uses five private registered development photos, manually traced paint boundaries, the existing trim height, and bounded continuation across gaps. Triangles fade near the trim and have a fixture exclusion. The local preview remains opt-in and fades away from the entrance. Its SHA-256 is 8e8fc8e988e6091feec508dadbf33b45f521e295d2e1eca79a750445cfb1ddb5. The original SPZ digest matched the prior inventory, and the earlier overlay remains on disk.

On the RTX 4050 workstation, CPU generation and five Chrome comparisons gave changed viewport shares of 12.38%, 10.83%, 15.16%, 5.95%, and 0% (outside the enabled area). The central lamp sample had zero difference wherever visible. Maximum rollback discrepancy was one RGB level. Three installed-link checks and 52 web tests passed. These percentages measure visibility. Room-wide automatic segmentation, independent final evaluation, training and a device performance benchmark were skipped. The outer part of the overhead view still shows some original smear. No final-test frames were opened. Private evidence lives in scratch/nyc-ceiling-surface-v3.

## Automatic ceiling development preview

NYC: local CPU inference on 960 photos, 36 proposed regions, 18 two-angle photo comparisons, five candidates passing individual gates, two distinct surfaces installed after combined review. Actual installed changes across four walking viewpoints were 7.15%, 0.13%, 0.53% and 0.15%. Large dark defects remain; three viewpoints show little benefit. The two-height synthetic mesh test passed. Scan 1 joined and Kitchen sharp had zero qualifying mesh openings. Web tests: 52 passed. Hardware: local RTX 4050 workstation, separate CPU ONNX environment. No final-test observations accessed. Universal repair, independent evaluation and performance benchmarking remain unverified. See docs/phase_reports/AUTOMATIC_CEILINGS.md.

## Background-visible ceiling gaps

Confirmed the left kitchen voids by switching Studio's scene background at identical camera poses and measuring the pixel response. The optional job now projects connected transparent areas from offset views onto each verified ceiling plane, bounds continuation by distance to observed ceiling colors, and renders the inferred color behind the splats. The source model and navigation are preserved. Remaining wall and ceiling texture smear can still be seen. Filled color is an estimate.

On the local RTX 4050 workstation, two regions passed eight before/after background-response checks across four walking poses and sideways offsets. Zero opaque pixels exceeded the eight-level change threshold in these checks. At the two installed kitchen angles, 17,533 and 14,716 near-background pixels were identified in the left-side ceiling window; zero of those pixels remained near background after enabling the layer. Both toggle restoration checks passed; all 52 web tests passed. Private evidence is in scratch/ceiling-black-fixed. Selected asset 18b434d1cf00324c6fa6298bc382171e6a28f8284d443d1eebdc77a43e869557. Other rooms, arbitrary camera positions, independent final observations and real ceiling texture in unseen regions were not verified.

## Scene-wide estimated ceilings in Studio

The previous backing faded with distance from a reviewed camera segment. The new opt-in “Estimate all ceilings” control builds a stationary underside across supported overhead regions in the model frame. It samples upper surfaces and nearby colors from splats or the appearance mesh. The same estimator runs on each model without hand-placed regions. Scene assets, collision, camera coordinates and scale are preserved. The estimated layer can be hidden at any time.

On the local Windows RTX 4050 workstation, Chrome exercised 12 upward views from six NYC development camera positions and two upward mesh views in Scan 1. At the two angles showing the largest opening, 31.2% and 25.5% of the sampled viewport crop matched the dark background within eight levels per channel. All those pixels left the near-background range when the estimate was enabled. Two additional NYC angles contained 0.5% and 0.4% near-background pixels, likewise covered. Remaining angles had less than 0.05% near-background pixels. Both mesh views exercised loading and toggling, with too little missing area to assess repair quality. All 14 toggle restoration checks passed (under 1% of crop pixels differing by more than eight levels). No browser exceptions. All 52 web unit tests passed. Private same-pose comparisons and the development camera protocol are under scratch/scene-ceiling-review and scratch/scene_ceiling_review.py.

Unseen fixtures and real texture cannot be verified from these comparisons. The estimator assumes an indoor +Y-up scene with a locally supported upper surface. Stacked floors, atria, sparse empty rooms, false coverage near windows and other device performance remain unvalidated. Independent final observations were left sealed.

## Flat painted ceiling layer

The scene-wide control now fits one horizontal opaque finish per detected connected ceiling region. The interior footprint spans enclosed gaps, adjacent elevations have vertical returns, and a lit midtone from local overhead samples supplies the paint. The layer participates in depth testing and can cover photographed fixtures that lie behind the fitted plane. Hide it to see the original capture.

Development verification on the Windows RTX 4050 workstation used 12 upward NYC views at six camera positions and two Scan 1 mesh views. Both installed layers used opaque depth-writing materials. All 14 on/off restoration checks passed, with no browser exceptions. The two largest measured NYC openings occupied 31.2% and 25.5% of the cropped viewport before enabling the layer. All near-background pixels within those openings were covered. Scan 1 had negligible near-background area in the two checked views. All 52 web unit tests passed, zero skipped. Private comparison frames and the protocol are in scratch/flat-ceiling-painted and scratch/painted_ceiling_review.py. Unseen rooms, stacked floors, true paint matching and independent final observations were not evaluated. No validation blocker on the two installed models.

## Merge of origin/main into the HP Omen branch (2026-11-30, branch merge/main-into-gpu-fidelity)

Merged origin/main 3d2a294. Conflicts: PLANS.md (both kept), sceneViewer.js (both kept), train_splat.py (both resume
methods kept; main's and ours each declared --checkpoint-every, now declared once). Python 571 passed, 21 skipped; web
44 passed, 8 skipped; trainer + gate tests in the splat env 11 passed; GPU kill-and-resume passed for both methods; lab
walkthrough loaded with no console errors. Not run: main's appearance comparison and ceiling-detection jobs; the other
laptop's reported results (their data is not on this machine). Machine: HP OMEN, RTX 5060 Laptop GPU.

## Flat ceiling layer on two lab models (2026-11-30, HP Omen, RTX 5060 Laptop)

Same-pose before/after at walking height (start, wall join, along a wall, under a light, middle of room), headless
Chrome, no exceptions. Lab full room and Scan 1 joined: 0.0-4.8 % of the screenshot changed (threshold 8 levels).
The mottled ceiling stays (the layer sits above the splats). Scan 1 joined under a light: the layer cuts jagged streaks
into the lamp. Layer left unchanged, off by default. Images (private): scratch/ceiling-review-hp2/. Not checked: NYC
(not on this machine), stacked floors, atria, windows, visual sign-off by the user. No tests run (no code changed).

## 2026-11-29 room: new camera solve, export fix, AFE end to end (2026-11-30, HP OMEN, RTX 5060 Laptop 8 GB)

New model: projects/3d-scan-2026-11-29-v2-23d387 (old project untouched). Cause of the old blur/ghosting: Studio's
"fine_tuned" COLMAP poses (median 10 cm moves); the multipass solve (anchors + LiDAR loop closure + BA) gains 1.0 dB /
0.048 LPIPS on identical training. SPZ export rounded SH to 4-5 bits (0.3 dB / 0.017 LPIPS); now 8 bits.
Final test (39 photos, opened once; old model trained on them): LPIPS camera-fit 0.395 -> 0.356 (Studio SPZ),
sharpness 0.54 -> 0.68, PSNR lower (old memorised the photos). Mesh within 5 cm 44 % -> 65 %.
AFE: scripts/splat/afe_run.py, also via reconstruct_multipass.py --check --afe; on this room 9 regions found,
6 tried, all rolled back (1-4 independent photos per region). Tests: Python 570 passed, 22 skipped, 3 errors under GPU
contention (pass alone); web 44 passed, 8 skipped; splat env 14 passed. Blockers: PromptDA run (dependency install
refused), VGGT (gated: Hugging Face sign-in + terms), AnchorSplat (torch 2.1 / CUDA 11.8 cannot run on this GPU).
Reports: docs/execution/{AFE_COMPLETENESS_AND_MODEL_AUDIT,LATEST_ROOM_FORENSIC_REPORT,
RECONSTRUCTION_FIXES_AND_EXPERIMENTS,FINAL_FULL_DETAIL_QUALITY_REPORT}.md; state AFE_RECONSTRUCTION_STATE.json.
PromptDA (2026-11-30, after approval): deps in tools/promptda/deps, genuine GPU inference on 724 room photos (714 passed
the LiDAR check); as the depth guide it made no measurable difference (21.71 dB / LPIPS 0.458 vs LiDAR 21.81 / 0.457,
8k steps). Kept opt-in: scripts/depth/promptda_frames.py.

## 30 November 14:18 scan appearance and phone walkthrough

Installed reversible, photo-refined textures at both viewer detail levels.
336 photos contributed after registration and visibility checks. On eight
reserved views, the updated default recovered 58.3% of photographed edges
within 2.5 pixels, up from 15.3% for the previous default. The splat retained
higher whole-image SSIM. The frozen set was opened once and retired. Edge
verified the installed model, both appearance options and the compact touch
layout. Repackaging reproduced the selected assets.

Windows, Intel Core i7-13620H and RTX 4050 Laptop 6 GB. 37 focused Python
tests and all 52 web tests passed, zero skipped. One local publishing test
required loopback access. The full Python suite and a physical phone were
not tested. See [the walkthrough appearance report](docs/phase_reports/SCAN_1418_WALKTHROUGH_APPEARANCE.md).

## Scan 1 joined Gaussian walkthrough repair

Installed a run-specific, reversible 3,567,817-splat appearance. Registered capture photos and high-confidence LiDAR supported 3,727 measured additions. Another 123,084 splats supply estimated continuations behind gaps. The original capture, geometry, frame, navigation and POIs passed hash verification.

The first frozen repair failed the edge-detail check and was retired. A narrower repair passed all nine checks on a fresh 13-view set, also retired. Pixels below 90% opacity fell from 1.229% to 0.510% on those views and from 0.564% to 0.00239% on ten walking views. Replaying the selected recipe reproduced its exact bytes. Repackaging and desktop and touch-emulated browser checks passed.

65 distinct focused Python tests and 52 web tests passed, zero skipped. The local publication test required loopback access. Windows, Core i7-13620H and RTX 4050 Laptop 6 GB. The full Python suite, physical handset and independent recapture were not tested. [Scan 1 joined phase report](docs/phase_reports/SCAN_1_JOINED_PHOTOREAL_REPAIR.md)

## Scan 1 joined floating splats

The selected Gaussian cleanup removes 16,412 airborne splats and shortens protruding axes on 4,545 others. It uses 406 registered camera views, confident measured depth and sight lines to the original scanned mesh. Seven candidates were evaluated on development data. The frozen release passed all eight checks on its one-time evaluation. The share of pixels with foreground opacity before the expected surface fell from 38.35% to 27.88% across ten targeted walkthrough views and from 1.095% to 0.982% across 15 reserved sensor views.

47 focused Python tests and 52 web tests passed, zero skipped. Windows, Core i7-13620H and RTX 4050 Laptop 6 GB. The full Python suite, independent recapture and a physical phone were not tested. [Floating-splat cleanup report](docs/phase_reports/SCAN_1_JOINED_FLOATER_CLEANUP.md)


## Scan 1 joined surface refinement

Installed a reversible surface-constrained photoreal appearance with 3,706,073 Gaussians. Premature visible opacity dropped from 27.88% to 5.03% across ten known problem views and from 21.22% to 7.01% across 18 unseen offset views. Fifteen candidates used development evidence. The selected asset passed all 9 checks after freezing and one-time evaluation on 17 reserved capture views. Fine chair details remain soft. All 28 protected hashes and both installed and rebuilt packages verified.

50 focused Python tests and 52 web tests passed with zero skips. Desktop and touch-emulated Edge passed. Windows, Core i7-13620H and RTX 4050 Laptop 6 GB. The full Python suite, a physical handset and an independent recapture were not exercised. [Surface refinement report](docs/phase_reports/SCAN_1_JOINED_SURFACE_REFINEMENT.md)

After reviewing the comparison, the user preferred the previous appearance. Restored it as the default for Scan 1 joined and retained both models. One desktop Edge check on Windows with the RTX 4050 Laptop passed. The restored aisle screenshot matched the preferred image pixel for pixel. IF-13 and all 28 protected hashes verified. Unit tests and physical handset checks were skipped for this metadata change. No blockers remained.

## Walk limit near photo spots (2026-11-30, HP OMEN, RTX 5060 Laptop 8 GB)

Photoreal close-ups fall apart far from where photos were taken (research report, reports/). Packages now carry
appearance.splat.capture_xz (photo positions on the floor plan, one per 10 cm cell; from splat.json
capture_positions in Studio's LiDAR route, or replace_splat.py --capture-poses). In walk mode with the photoreal view
shown the camera stays within 0.4 x eye height (0.64 m here) of a photo spot; it may walk back in from outside; fly
mode and the mesh view are free. v3 package updated in place (backup runs/jana/v3_scene_package.before_walk_limit.json):
441 spots, 569 of 9191 walkable cells (6 %) now out of reach. Browser: limit stops 0.637 m from the nearest spot, mesh
toggle lifts it, viewer self-test 10/10. Tests: web 45 passed, 8 skipped (no built site); Python test_capture_area
passed (2 plyfile tests skipped in system Python). Full Python suite not re-run.

## Floaters removed and see-through spots filled on v3 (2026-11-30, HP OMEN, RTX 5060 Laptop 8 GB)

scripts/splat/clean_fill.py (opt-in, new PLY): renders walking views from the package's photo spots (200 spots x 8
headings x 3 pitches), finds scanned-mesh surface seen through the splat (opacity < 0.3 in >= 2 views, no solid splat
within 5 cm) and fills it with thin discs coloured from the mesh texture, matched to the splat's rendered colour within
25 cm (estimated colour). Floaters: splats > 30 cm from the mesh with < 4 neighbours in 8 cm, plus faint haze > 15 cm.
Stricter floater rules (10-20 cm) removed real content and cost 0.004 LPIPS on dev, so they are not the default.
v3 -> projects/3d-scan-2026-11-29-v3c-23d387: 388 splats removed, 6344 discs (1.4 m2) added. Dev (39 photos):
LPIPS cf 0.3244 -> 0.3250, PSNR cf 21.61 -> 21.65, holes 0.0013 -> 0.0007; close-ups: black see-through patches on the
ceiling are filled, frames intact. Mesh fit 74.1 %, viewer self-test 10/10. Tests: test_clean_fill 2 passed (splat
env). Not done: SuperSplat touch-up by hand (needs the user), areas the mesh itself does not cover stay empty.

## Round 2 abstract PDF (2026-11-30, HP OMEN, RTX 5060 Laptop 8 GB)

submission_round2/ (abstract.html, print.sh, 5-page PDF; contains home photos, not committed). New measurement on v3c's
route grid with web/js/routePlan.js in Node: 200/200 random pairs in the largest walkable region, 196/200 over all free
cells, 0 path segments outside free cells, 11.9 m2 walkable. No test suite run (no code changed). Not checked: browser
route display, POIs (v3c has none), visible-window fps, tape scale. Blockers: team details, capture provenance, live app
and video links; the published demo is the older iPhone 14 room.

## v3c can be published (2026-11-30, HP OMEN, RTX 5060 Laptop 8 GB)

Two faults: (1) v3c's 60_texture still held the old splat, so Publish / Set scale would have replaced the new one;
(2) IF-13 lacked appearance.splat.capture_xz, so a rebuild failed. Fixed: schema + test; v3c 60_texture now matches
90_package (90_package untouched; backup runs/jana/backup_v3c_before_texture_fix). Publish tested on a copy: same
splat and walk limit, a test label reached the site. Python 573 passed, 25 skipped, 1 failed in the full run
(test_scan_challenger private launch; 4 passed alone, with and without this change). Not run: web tests, browser check
of the published site, Set scale. v2 and v3 still hold the old splat in 60_texture (not fixed).

## Merge of origin/merge/main-into-gpu-fidelity f6b0a55 (2026-11-30, HP OMEN, RTX 5060 Laptop 8 GB)

No conflicts. Python 601 passed, 26 skipped; web 45 passed, 8 skipped (no built site). v3c publish retested on a copy
with the merged package builder: same splat and walk limit. Not run: browser checks, GPU training. No blockers.

## v3 home model published to the repository (2026-11-30)

At the user's request, with confirmation that the repository is public and the household agrees:
projects/3d-scan-2026-11-29-v3-23d387 viewer package only (scene via LFS). No raw photos, training logs or 60_texture,
so "Publish / export" and "Set scale" do not work from a clone. No code changed; no tests run; package hashes checked.

## v3 can be published (2026-11-30, HP OMEN, RTX 5060 Laptop 8 GB)

Same data fix as v3c: 60_texture now matches 90_package (90_package untouched; backup
runs/jana/backup_v3_before_texture_fix). Publish tested on a copy: same splat and walk limit, a test label reached the
site. No code changed; test suites not run; browser and Set scale not checked. v2 still holds the old splat.

## v3 renamed "Home", six labels published (2026-12-01, HP OMEN)

Published with the Studio; splat and walk limit unchanged, published file hashes verified. Browser-planner path test in
Node: Dining Table, Tv, Wardrobe, Curtains are mutually reachable; Sofa and Recliner have no free cell within 1 m, so
no path reaches them. Backup runs/jana/backup_v3_before_publish_home. Not run: browser check, test suites (no code
changed).
