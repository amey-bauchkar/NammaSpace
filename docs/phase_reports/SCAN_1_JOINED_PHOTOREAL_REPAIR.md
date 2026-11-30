# Scan 1 joined photoreal walkthrough

The selected Gaussian appearance has 3,567,817 splats and takes 63,633,441 bytes. It retains all 3,441,006 original splats and their exact positions, rotations, scales and opacities. The scan's mesh, scale, camera frame, walking grid and points of interest remain intact.

## What changed

437 registered iPhone 17 Pro views contributed high-confidence ARKit LiDAR and RGB observations. Repeated observations supported 3,727 new surface splats. Spatial and luminance filtering gently reduced colour variation on low-texture surfaces. The original directional colour still represents reflections and changes with viewing angle. The rendering model follows the original real-time Gaussian representation. [Kerbl et al., 2023](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)

123,084 additional diffuse splats continue wall, ceiling and floor surfaces behind weakly covered areas. Their geometry and colour are estimates. The repair excludes documented openings, measured free space, and proposed samples that would cover an opaque surface visible in the capture. Each estimated patch lies within 85 cm of a visibility gap on a surface with the same dominant orientation. Independent checks compared decoded model depth with confident sensor measurements. Against the scanned mesh, the median distance of the measured additions was 2.67 cm.

## Selection and evaluation

The parent used all 1,501 photos and 24,000 training steps. For this repair 874 images were eligible for fitting. Nineteen development photographs and ten fixed walking views informed selection. A GPU colour fine-tune at 1,000 and 2,500 iterations introduced mottling. Its development perceptual errors were approximately 0.477 and 0.499 against 0.434 for the original. More extensive plane fills and stronger smoothing also lost fine detail.

An initial repair failed its frozen edge-detail requirement on 13 reserved views and was retired. A second round compared narrower fills on the development views. The selected repair kept edge F1 within 0.005 of the original there and closed substantially more walking-view gaps than the 40 cm alternative. A new manifest froze the model, inputs, camera list, scoring programs and acceptance criteria before opening 13 different reserved observations. These had a six-frame buffer from the repair's training views, development views and first test. Both test sets were opened once per frozen comparison and retired. The historical 151-frame final block stayed sealed. The evaluation tests the repair on a shared capture. The original model had already seen the photos.

| Mean over 13 fresh reserved views | Original | Selected |
| --- | ---: | ---: |
| Pixels below 90% opacity | 1.229% | 0.510% |
| Pixels below 50% opacity | 0.0438% | 0.0156% |
| PSNR, dB | 15.721 | 15.746 |
| SSIM | 0.6414 | 0.6426 |
| LPIPS, lower is better | 0.4277 | 0.4271 |
| Flat-region texture error, lower is better | 2.163 | 2.141 |
| Edge F1 | 0.4747 | 0.4700 |
| Rendered depth within 5% of confident LiDAR | 74.10% | 73.94% |
| Rendered surface over 35 cm too close | 0.568% | 0.568% |

All nine acceptance checks passed. On the ten fixed walking views the share of pixels below 90% opacity fell from 0.564% to 0.00239%. No pixel in those ten repaired views fell below 50% opacity. Poorly captured chair legs, reflective objects and inferred patches can still look soft when approached from a new angle.

## Reproduction and rollback

The private run recipe records the measured samples separately from the inferred backing. Its inputs include the original SPZ, capture and mesh hashes, the visibility mask, registered openings, transforms and filtering settings. The normal photoreal worker replays the recipe and requires output SHA-256 `c6a5e0a6bd7db9ac18381cdf4e1fb7201070dcc5283f55e77a5047caea171df0` before installation. Only this run opts into the recipe.

The run's private `appearance_versions/repair-c6a5e0a6bd7d` directory contains the evaluation records and the installation snapshot. To restore the previous appearance, restore the snapshot's project settings, texture metadata and package manifest to their original locations. The previous Gaussian asset is preserved at its original path. The original run had no `65_splat/status.json` file. Archive the repair's status separately when restoring that original Studio state.

## Verification

The Studio worker reproduced the exact selected bytes. A separate package rebuild reproduced the selected appearance and original mesh levels. Both packages passed IF-13 file verification. All 24 original capture and scene file hashes matched the pre-repair snapshot.

Desktop Edge and a 390 × 844 touch viewport opened the installed Gaussian view by default. Keyboard and touch movement changed the camera position. Both viewers switched to the mesh and back, with no scene errors.

65 distinct focused Python tests and all 52 web tests passed, with zero skipped. The Python checks covered Gaussian serialization and transform handling, room completion, private evidence, raw Polycam input, mesh import, packaging and publication. The publication test required localhost access. Hardware was a Core i7-13620H and GeForce RTX 4050 Laptop with 6 GB VRAM on Windows. The existing gsplat environment supplied the renderer and remained intact. The full Python suite, a physical phone and an independent recapture were outside this verification.
