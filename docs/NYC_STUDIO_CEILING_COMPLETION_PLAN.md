# NYC Studio ceiling completion implementation plan

## Outcome

Add an opt-in **Estimated ceiling** layer to Studio. Start with NYC Room – Verified Model and use the same detection, candidate generation and acceptance logic across supported imports. The job runs unattended and reports which patches it recovered from photos, which patches it estimated and which areas it skipped. Accepted patches should look continuous from several walking viewpoints, follow supported ceiling geometry and preserve fixtures, wall boundaries and every protected part of the original scene.

For NYC, keep the current model, display orientation and opening view. The visible light near the smeared ceiling is a protection target and a repeatable review landmark. The first deliverable is a per-patch visibility report. The first viewer deliverable is a reversible ceiling layer with a fixed-view before/after comparison, provided the candidate passes the development checks.

## Starting evidence

- The packaged NYC SPZ contains 1,126,756 Gaussians in the reconstruction frame. Studio rotates the display using the fitted floor normal. Use the same transform for the splat and all ceiling assets. Keep scale in model units.
- In the current training set, 2 of 960 camera axes point upward by at least 25 degrees. Count actual projected pixel coverage, including image edges, before concluding that an area is unseen.
- The strongest sparse ceiling-plane proposal above the capture path had 1,586 inliers within 0.022 model units. Its occupancy test found only six cells in the largest enclosed gap. That result supports local investigation and supplies no basis for a room-wide sheet.
- Looking up from the NYC opening view shows smearing around a visible light. Treat missing coverage and blurry foreground splats as separate failure modes. A patch behind opaque smear can leave the visible result unchanged.
- The existing `roomfill.py` path fits one room box and can use photo-derived colors. Reuse the calibrated projection and existing estimated-surface viewer conventions. For obstructions and fixtures, require stronger evidence than the median-color fallback. The existing estimated GLB renderer installs a vertex-color material, so a textured ceiling patch needs an explicit material path and a browser regression test.

## Implementation sequence

### 1. Map what the NYC cameras actually saw

**Inputs:** existing NYC training photos, intrinsics, poses, COLMAP tracks, packaged SPZ and Studio display transform. Resolve the project and exact export once. Hash the inputs, save selected development camera IDs and keep raw imagery and per-view results in private workspace storage.

1. Detect local ceiling candidates from points above the camera path, near-horizontal surface support and adjoining upper wall boundaries. Fit connected regions separately. Report residuals, support area, competing plane hypotheses, distance to the nearest observed boundary and uncertainty in height. Skip slopes and steps where their geometry cannot be resolved.
2. Project each candidate region into registered training photos at source resolution. Verify bounds, intrinsics, lens model, incidence angle and exposure. Group near-duplicate viewpoints. Use available depth or geometry to reject occluded rays and retain an explicit unknown state where occlusion cannot be established. Track measured sensor depth and estimated depth separately.
3. Generate a UV-space report for each connected region with source crops, view counts, coverage, fixture masks and three types of location: observed ceiling pixels, supported gaps, and unsupported areas. Cross-check the region around the NYC light against direct source images. Use this report to choose the best supported prototype patch automatically.

**Exit:** one useful NYC patch supported by photo or boundary evidence, or a report identifying precisely where and why the job abstained. A few rankable plane inliers alone do not pass this stage.

### 2. Generate candidates in order of evidence

Each patch has a polygon, surface transform, mask, view support and provenance. Split patches at wall boundaries, scale breaks and fixture exclusion margins. Preserve valid source geometry and pixels. Keep any visual mask of unsupported splats as part of the estimated layer so toggling restores the original render.

| Candidate | Intended use | Behavior |
|---|---|---|
| Current flat fill | Comparator | Use Studio's existing plane and local color approach on equivalent eligible patches. Also render the original with the layer off. |
| Photo reprojection | Ceiling pixels visible in registered images | Fuse sharp, exposure-matched samples with compatible depth and view support into one patch texture. Keep source view references for review. |
| Local texture continuation | Small gaps with a supported surface | Continue nearby color, lighting and repeated patterns in a shared texture atlas. Require support on the patch boundary and cap extension distance. |
| Pretrained inpainting | Patterned or unevenly lit gaps that the existing methods handle poorly | Generate bounded proposals using observed boundary pixels, validity and fixture masks. Run inference privately. Score against independent evidence before accepting outputs. |

Generate every accepted texture in a single ceiling atlas per surface so the result stays fixed as the camera moves. Preserve enough atlas resolution for close views. When an area has no image evidence, limit completion to the surface appearance supported by the boundary. Preserve or abstain around unresolved lights, fans, vents, beams and decorative edges. Large unsupported voids stay open.

**Training decision:** benchmark pretrained proposals against reprojection and local texture first. Fine-tune only if the development benchmark identifies a repeatable pattern or texture failure and sufficient ceiling-specific training examples exist. Use realistic irregular masks over captured ceilings, split by room or building before mask creation, and keep training, development and final observations separate. Train a patch inpainting model before considering any change to reconstruction training.

### 3. Integrate with Studio

1. Implement a shared ceiling job with adapters for packaged meshes, registered photo or LiDAR projects, and splat-only projects. Reuse calibrated projection and estimated-surface packaging where they fit. Keep the ceiling job available for existing runs without requiring a whole reconstruction.
2. Produce a versioned, checksum-bound asset and private evaluation report. For NYC, load it in the existing `splatProject` walkthrough. For normal scene packages, use the estimated-appearance path with a backward-compatible extension for texture and provenance if needed. Keep absent or unsupported assets harmless to older packages.
3. Render the ceiling layer with its sidedness, occlusion and color handling verified in Chrome. First try a patch behind the accepted surface so observed foreground details stay visible. If smear remains, test a reversible mask limited to unsupported ceiling splats. Use the exporter or viewer's existing splat filtering if it can apply the mask without changing other rows. Skip a masked candidate if its support leaks outside the ceiling or overlaps a protected object. Compare layer on and off with identical cameras.
4. Add **Show estimated ceiling** and **Hide estimated ceiling**, with a visible estimate label when enabled. Show readable status for completed, partially completed, insufficient evidence and failed jobs. Stage outputs privately and switch the selected version only after checks pass. Keep the original SPZ, meshes, navigation, POIs, scale and frame available throughout. Estimated surfaces stay out of pick, collision, routing and measurement geometry.
5. Bound patch size, candidate count, memory and runtime. Save inputs, masks, outputs and stage results under a fingerprint of source, code and configuration. Resume compatible work and discard incomplete output. Run locally first and preserve the gsplat environment.

## Test and acceptance protocol

1. **NYC development review.** Freeze a repeatable set of development poses: upward views near the visible light, oblique views along ceiling-wall joins, and a short route across the opening area. Include views that should remain unaffected. Assess both true holes and smearing. Review original, flat fill and proposed layer at the same poses and render settings. Where recovered source pixels exist, score against support images kept out of the patch fit. NYC views that informed the splat, camera registration, region choice or previous tuning stay development evidence.
2. **Known-ceiling benchmark.** Select captures with verified ceiling coverage and intentionally withhold realistic patches and related source views from the inputs used to fit them. Include plain paint, a repeating pattern, fixture boundaries, and a multi-level or sloped ceiling. Include a negative case with weak support. Group neighbouring frames and revisits. Split by room or building, with a separately reserved final set. Run the same configuration on every eligible case.
3. **Calibrate numeric gates on development only.** Track accepted and skipped area by support type, color or texture error against known ceiling pixels, seam color and gradient error, measured depth residual where available, projected fixture overlap and viewpoint consistency. Measure frame time and load overhead in Studio. Use grouped per-room and per-patch comparisons so a large easy ceiling cannot hide a regression near a light. Freeze the score thresholds and regression tolerances after development calibration.
4. **Hard gates.** Reject a patch if it leaks beyond its ceiling boundary, covers a protected fixture, has a conflicting surface height, has insufficient evidence for its claimed provenance, or breaks the viewer. Confirm zero edits to protected assets by digest. Compare screenshots outside the patch mask with render-repeat tolerance. A model-generated patch must improve on the strongest non-generative candidate on the applicable development checks before it can advance. Lower confidence produces a smaller accepted area or an explicit skip.
5. **Independent evaluation.** Freeze the candidate-selection code, candidate hashes where applicable, protocol, masks, data split, comparison method and software versions before opening final observations once. Retire the final set after the decision. Where independent evidence is unavailable, retain the result as a private development preview. Apply the same protocol to additional meshes, photo/depth projects and splat-only imports before making a general improvement claim.
6. **Failure and recovery tests.** Exercise missing camera files, invalid transforms, ambiguous height, low overlap, fixture touching the mask, dark or saturated views, SPZ occlusion, corrupt assets, interrupted work and stale packages. Check normal mesh walkthroughs and the NYC splat viewer, including toggling, reopening, reset and rollback. Report failures, abstentions, skipped checks, test counts, runtime and hardware in PLANS.md and the phase report.

## Delivery order

1. **NYC evidence report** with calibrated photo visibility, candidate ceiling boundaries and fixture exclusion masks. Uses the present workspace captures.
2. **Private NYC Studio comparison** with a photo-based or locally textured candidate for an eligible patch and repeatable before/after views.
3. **Vision-model benchmark** on known ceiling patches, with a keep-or-skip decision based on measurable improvement over the existing fill.
4. **Reusable Studio job** with import adapters, checkpoint and packaging safeguards, and automatic patch acceptance or abstention.
5. **Release decision** based on frozen independent evaluation and real browser performance.
