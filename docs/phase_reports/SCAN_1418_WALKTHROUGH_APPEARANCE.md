# Walkthrough appearance for the 30 November 14:18 scan

Studio now opens the photo-refined textured mesh for this scan. The earlier
Gaussian view blurred door hardware, cabinet handles and the tiled backsplash.
It remains available through the appearance control. Both mesh levels share
the same 191,287 triangles as before. New assets have versioned names, and the
local package and texture manifest both select them on rebuild.

## Refinement

The input contained 698 complete keyframes at 1024 × 768. Eight observation
indices were reserved for development and eight for a single final comparison.
The new refinements excluded five neighbouring frames on either side of each
index as well. Of 522 eligible photos, 259 aligned directly through image
features and mesh correspondences. Another 77 used a nearby registered pose.
Projection used mesh visibility, grazing-angle and depth-edge rejection, and
a forward/backward optical-flow check. Local corrections were weighted by
surface texture contrast to avoid exposure patches on painted walls. All
depth used for visibility came from rendering the original mesh.

Development compared the existing mesh and splat, two photograph bakes,
sharpening, flat-area filtering, a screen-space blend and a denser splat.
The latter trained from 425,000 seeds for 7,200 steps on 125 individually
registered photos. It introduced streaks in areas with poor view coverage.
The blend showed outlines around shifted edges. The selected texture kept
door edges and tile joints visible without the wall patches seen in the
stronger colour correction. Most of the visible improvement came from
switching the default appearance.

## Frozen comparison

The full and mobile texture assets, the scoring code, comparison models and
acceptance thresholds were hashed before opening the eight final observations.
All eight were scored and the set was retired. Six camera poses matched the
original mesh directly. Two used the global registration. Every appearance
was rendered at the same pose and scored against the full photograph at
512 × 384. Mesh sampling used 2× supersampling per axis. The earlier splat
had trained on these photos. The original mesh also came from this capture.
The separation applies to this refinement.

| Mean across eight final views | Previous default splat | Original mesh | Installed texture |
| --- | ---: | ---: | ---: |
| Photographed edges recovered within 2.5 pixels | 15.3% | 60.6% | 58.3% |
| Edge precision | 63.5% | 60.0% | 61.1% |
| Edge F1 | 0.239 | 0.600 | 0.592 |
| PSNR | 18.76 dB | 15.90 dB | 15.98 dB |
| Luminance SSIM | 0.709 | 0.689 | 0.692 |

The old splat scored higher on overall pixel similarity. The selected
appearance passed the frozen detail criterion against the previous default
and both similarity guardrails against the original mesh. Glossy cabinets,
the damaged doorway and thin chair parts still show capture artifacts.

## Delivery and verification

- The installed full and light assets are 18,409,016 and 9,313,020 bytes.
  Checked every non-image buffer view against each original LOD and verified
  16 original file hashes. The original geometry, navigation, cameras, POIs,
  scale, frame, starting pose and splat remain available. A fresh package
  rebuild selected identical appearances and passed file integrity validation.
- The manifests and project preference from before installation are in the
  run's private `appearance_versions/5a1073f7f2` folder. Restoring those three
  metadata files restores the previous walkthrough. The versioned assets and
  local comparison screenshots are outside the publication file list, except
  for the two active model assets.
- Checked the actual running Studio in Edge at desktop size and with a
  390 × 844 touch viewport. Both loaded full detail and switched to the splat
  and back. On narrow screens the scene occupies 75% of the viewport height,
  and the minimap starts closed. Verified map opening and closing, movement
  controls, help and the absence of horizontal overflow.
- Windows, Intel Core i7-13620H, RTX 4050 Laptop GPU with 6 GB VRAM.
  Open3D 0.20 CPU raycasting and the existing PyTorch 2.4.1 / CUDA 12.4 /
  gsplat 1.5.3 environment. The dense training trial took 237 seconds.
- 37 focused Python tests passed with zero skips. One publishing and scale
  test needed loopback access on rerun. All 52 web tests passed with zero
  skips. The full Python suite and a physical handset were not tested.
