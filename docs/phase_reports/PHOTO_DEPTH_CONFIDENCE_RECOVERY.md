# Photoreal recovery for unsupported depth confidence

30 November 2026

The walkthrough import succeeded. The photoreal worker then stopped at the
depth confidence decoder. The archive had 698 complete photo, pose and depth
sets. Its confidence values had no established mapping to the supported
categorical levels, so the strict reader continues to reject them.

The recovery route triangulates photo features using the export poses. For an
export without a mesh alignment sidecar, Studio can use Open3D from the
optional LiDAR tools to render the textured mesh, match its features to the
photos, and recover placement from consistent camera solutions across the
scan. When it has a placement, Studio learns the appearance from the photos
with fixed centers sampled on the imported mesh. The depth grids are omitted.
The original mesh and viewer assets are retained when the local scene package
receives a new versioned appearance asset.

## Verification

- Windows, Intel Core i7-13620H and 6 GB NVIDIA RTX 4050 Laptop GPU. Used the
  existing PyTorch 2.4.1 CUDA 12.4 and gsplat 1.5.3 environment. Open3D 0.20.0
  handled the CPU mesh rendering.
- The first recovery attempt finished 30,000 GPU steps using triangulated
  photo points. It only placed 11% of solid splats within 5 cm of the mesh,
  below the existing 30% gate. Studio retained the walkthrough and the
  failed attempt artifacts.
- The successful attempt found agreement in 25 of 54 sampled views. It
  trained on 698 photos for 8,376 steps (309 seconds, 1.14 GB peak GPU memory),
  using fixed surface points and zero depth weight. All sampled solid splats
  were within 5 cm of the imported mesh, with a median distance of 4.6 mm
  to the sampled surface. This is a placement check against the source mesh.
- Reopened the installed SPZ and verified its hash and 172,567 splats.
  Verified 16 original file hashes and the unchanged mesh, navigation,
  POIs, scale, frame and start view in the package. A local Edge session
  displayed the photoreal view and switched back to the original mesh.
- 62 focused Python tests passed with zero skips across the reader, poses,
  trainer, package and import suites. The sandbox's default temporary path
  exceeded Windows path limits on an earlier run. A short workspace path
  resolved fixture setup. The single loopback test passed when rerun with
  local network access.

The full repository suite, physical mobile viewing, and held-out appearance
scoring were outside this validation. No held-out quality claim is made for
this production conversion.
