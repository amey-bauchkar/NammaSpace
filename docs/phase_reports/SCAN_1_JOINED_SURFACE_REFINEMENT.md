# Scan 1 joined photographic surface refinement

The user preferred the previous walkthrough in the side-by-side comparison. Scan 1 joined again defaults to that 3,551,405-Gaussian appearance. The 3,706,073-Gaussian refinement remains available in the run history. For the preference change, one local Edge walkthrough check on Windows with the RTX 4050 Laptop passed. The restored chair-aisle screenshot matched the previous image pixel for pixel, the live package passed IF-13 verification and all 28 protected hashes matched. Unit tests and physical handset checks were skipped for this metadata change. No blockers remained.

During evaluation of the refinement, the share of pixels with visible opacity in front of the scanned surface fell from 44.98% to 1.77% at the inspected chair row. The desk-row view fell from 13.61% to 0.73%. The capture still leaves soft or incomplete detail around some chair legs, cables and reflective edges.

## Appearance repair

The renderer continues to draw the Gaussian model. Thin Gaussians follow the scanned furniture surfaces. The repair re-seated 30,944 existing Gaussians, removed 3,100 original model rows, and added 150,443 samples from the original photographic texture atlases and 7,325 samples supported by repeated high-confidence LiDAR returns. The parent’s remaining 123,081 estimated backing samples are identified separately. Scanned mesh depths, interpolated backing and measured sensor depth have separate provenance. Studio reconstructs the exact SPZ using a private replay bundle.

Surface-constrained Gaussian representations informed the choice of thin footprints aligned to the captured geometry. This implementation encodes ordinary SPZ ellipsoids for the existing viewer. [2D Gaussian Splatting](https://surfsplatting.github.io/) and [SuGaR](https://anttwo.github.io/sugar/).

Fifteen candidates covered whole-room surface replacement, photo fitting, relocation of colored splats, local repairs and direct attribution of opacity in front of scanned surfaces. The local repair traced individual Gaussians through the renderer and reduced the opacity of those responsible for the visible streaks. The 373 geometry-fitting views yielded 417,353 repeated LiDAR samples. A separate experiment optimized colors and opacity against 744 fitting photos. Its broad surface replacement reduced fine detail. Stereo was also evaluated on 36 camera pairs. Only 175 cells repeated across pairs, and none of those estimated stereo points were used for installation.

## Evaluation

Selection used 19 development photos, ten known obstructed views and ten ordinary walking directions. The selection rule minimized obstruction while limiting changes to photographic detail, coverage and measured depth. The candidate, byte-identical replay, evaluation scripts, baseline and decision rules were hashed before either final observation set was opened. The registered sensor evaluation used 17 reserved views from the same capture. They were withheld from this refinement, although the original parent used the full capture. The camera-offset evaluation used 18 new traversable viewpoints, displaced 28 cm from the known aisle positions with changed sight lines. The final observations were evaluated once and retired. The repository’s separate 151-view final time block remained sealed.

| Walking measure | Previous | Refined |
| --- | ---: | ---: |
| Known aisle pixels with premature opacity | 27.88% | 5.03% |
| Mean opacity ahead of scanned surfaces | 18.89% | 3.80% |
| Offset-view pixels with premature opacity | 21.22% | 7.01% |
| Ordinary walkthrough pixels below 90% opacity | 0.0026% | 0.0022% |

Walking obstruction is the mean share of evaluated pixels with over 10% opacity before the expected scanned surface. These checks use conservative mesh visibility. The following measurements compare the delivered Gaussian model with real sensor depth and photos.

| Reserved capture measure | Previous | Refined |
| --- | ---: | ---: |
| Photo PSNR (dB) | 16.129 | 15.894 |
| Photo SSIM | 0.693 | 0.687 |
| Perceptual distance (LPIPS, lower is better) | 0.455 | 0.470 |
| Photo edge F1 | 0.501 | 0.499 |
| Pixels below 90% opacity (%) | 0.0313 | 0.0318 |
| Pixels below 50% opacity (%) | 0.0001 | 0.0001 |
| Depth within 5% of confident LiDAR (%) | 85.795 | 87.360 |
| Pixels more than 35 cm ahead of LiDAR (%) | 1.225 | 1.219 |
| Visible opacity ahead of confident LiDAR (%) | 1.836 | 1.476 |

All 9 frozen checks passed. Scoring used identical cameras and raster settings on both decoded SPZs. The retained geometry still has missing thin details from the capture. The original-mesh visibility masks can also miss actual objects.

## Delivery and verification

Release SHA-256 `c5b729eaee2f8b73136334e78005331ab63947f3b699ee896a667f64914c9d9a`, 64,981,338 bytes. The Studio worker reproduced the release and installed it in the selected run. The live package and a separate rebuild both passed IF-13 file verification. All 28 preserved capture, scene and prior appearance hashes matched. The mesh, frame, scale, POIs and navigation kept their original registration.

The private appearance history contains the evidence, comparison and prior metadata. Restoring the four metadata files under `appearance_versions/surface-c5b729eaee2f/installation-n_h9vzfn` restores the previous default. The public scene contains the SPZ. The source photographs and private replay evidence stay in the local run.

Desktop Edge loaded the released asset, moved, toggled the mesh and returned to the Gaussian view. A 390 × 844 touch viewport also loaded it by default and exercised the walking controls. Both recorded zero scene errors. Windows, Core i7-13620H, RTX 4050 Laptop 6 GB, existing gsplat 1.5.3 and Torch 2.4.1 CUDA 12.4. The focused Python suites passed 50 tests and the web suite passed 52, with zero skips. The full Python suite, a physical handset and an independent recapture were outside this verification.
