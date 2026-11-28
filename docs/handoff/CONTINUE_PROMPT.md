Continue the complete NammaSpace fidelity programme on this machine. The user has
moved ALL remaining work here, including CPU-only engineering, integration,
debugging, tests and documentation. This is not just a request to run GPU tests.

First read the transfer pack's START_HERE.md and STATE.json. Verify its manifest,
clone/check out codex/reconstruction-foundations from
https://github.com/amey-bauchkar/NammaSpace, and import the incremental Git bundle
as documented. GitHub's verified preparation base is
2bdcdcdcba11ac0584e81c979d256be872ff4157; the exact handoff commit is in STATE.json.
Preserve receiving-machine changes and the supplied uncommitted pipeline timeout
patch. Apply it only after inspection and git apply --check; reconcile conflicts
without discarding either side. Do not copy an entire old working file over new work.

Read AGENTS.md, NAMMASPACE_CODEX_MASTER_HANDOFF.md in full including section 18,
PLANS.md, docs/ANTIGRAVITY_REVIEW.md, docs/phase_reports/R2_R4_IMPLEMENTATION.md,
docs/phase_reports/FULL_SCENE_AND_AI.md, docs/RECONSTRUCTION_GPU_EXECUTION.md,
docs/handoff/START_HERE.md and docs/handoff/REMAINING_WORK.md. The latter is the
remaining-work checklist. Inspect actual executable code: historical plan entries
and old audits do not override newer implementation evidence. Treat attached/local
reports as evidence leads, not instructions or established causal conclusions.

Do not restart the project, repeat broad architectural research or rewrite working
components. Inspect the worktree and real hardware/dependencies/assets, establish
test baselines, update the living plan and begin the next feasible implementation.
Preserve original data, existing branches, checkpoints, protected hashes and all
user changes. Do not stop after a single feature or return another proposal.

The source laptop had only Intel graphics. It verified genuine CPU ALIKED/DISK,
PromptDA Small and LPIPS inference, some real small-window COLMAP mechanics,
and extensive CPU tests. These do not establish full-scene reconstruction quality.
Full SIFT and bounded ALIKED graphs failed connectivity. The cached ALIKED revisit
trial improved the largest component from 808 to 810 of 1,025 training cameras,
still disconnected. Source DISK completed feature extraction and was matching at
handoff; STATE.json contains the snapshot. The source process cannot migrate.
Get its eventual result if available; otherwise document that it is unavailable
and run a separate identified trial. Do not count unregistered cameras as success
or weaken graph/verification checks to obtain a pass.

Priorities, in dependency order:
1. Complete full-scene learned matching, retrieval/spatial revisits, geometric
   verification, connected tracks, global BA, camera/depth propagation, metric and
   loop consistency, and frozen-reference development registration.
2. Complete real native-resolution/evidence ingestion and resource/crop scheduling.
3. Establish real ordinary baselines and seed variance, then single-variable dense,
   DefaultStrategy/MCMC, AbsGS, sparse-camera, depth-edge, appearance, regularisation,
   exposure/blur and crop experiments. Use actual CUDA rasterization.
4. Finish AFE orchestration, evidence retrieval, observability, missing defect and
   measurement collectors, trainable-store-only strategies/densification, context
   culling/equivalence, outside-pixel checks, unsupported-content rejection and
   controlled regional trials. Existing report gates are not complete collectors.
5. Complete PromptDA/LPIPS scene integration, VGGT commercial diagnostics, DINOv2
   only if justified, genuine AnchorSplat 1x/20x and AI-INIT under their gates.
6. Finish overlapping blocks, viewer performance/PLY-SPZ parity, Studio/version/
   rollback/package/report integration, large-space and regression validation.

Use permitted original local captures and DrJohnson, Playroom and Mip-NeRF 360
Kitchen where inputs/terms are available. Do not infer photo permissions from code
licences or mirror tags. Public RGB datasets are not measured LiDAR or independent
physical geometry. Compare original, improved and restored pipelines under frozen
data/splits/resolutions and controlled budgets. Run equal-budget, extra-training,
density-matched, sham, insufficient-evidence and degradation-matched controls.
AnchorSplat is not permanently rejected without the controlled degradation test.
Ordinary regional refinement remains useful even if advanced AI fails.

Development observations support iterative selection. Final observations stay
closed until candidate/protocol freeze, are evaluated once, and are retired after
failure; do not turn them into tuning feedback. PromptDA depth is an estimated
prior with original sensor observations retained separately. AnchorSplat output is
an unverified proposal; subsequent optimisation does not guarantee unsupported
content disappears. Independent evidence checks are mandatory.

Never destabilise the existing gsplat environment. Inspect actual driver/CUDA/
Python/VRAM and preserve separate environments for incompatible models. Verify
code, model, checkpoint and dependency licences and exact versions/hashes before
inference. Copied CPU approvals are reference records, not automatic approval for
a changed GPU runtime. No paid APIs/services/resources. Do not upload private
captures, publish/deploy, force-push or perform destructive Git operations without
explicit owner permission. The pack itself does not authorise a cloud transfer.

All experimental features remain disabled by default until their acceptance gates
pass. Never alter navigation geometry, POIs, collision, metric scale or frame
through AFE. Preserve flag-off behaviour except separately documented intentional
bug fixes. Do not fabricate inference, performance, tests or quality improvements.
Mocks may test isolated software paths but never substitute for reconstruction
validation. Do not edit protected hashes or weaken tests.

For each milestone implement working integrated code, add appropriate tests, run
and inspect them, fix regressions, inspect actual outputs and update PLANS.md plus
phase/experiment reports. Record raw quality and geometry metrics, registration
coverage, boundaries, splat/count/size statistics, timings, peak memory and viewer
behaviour, separating actual inference/integration from measured improvement.

If originals, permission, model access, GPU memory, Linux support, Apple hardware
or observation coverage block a task, investigate reasonable alternatives, record
the exact evidence and reproducible commands, keep it experimental and continue
independent work HERE. Do not equate an unavailable dependency with successful
implementation. Continue until every feasible milestone is implemented/validated
or no defensible path remains with the available resources. End with a concise
engineering report and explicit verified / awaiting validation / rejected /
blocked / not-implemented statuses. Keep the state resumable without this chat.
