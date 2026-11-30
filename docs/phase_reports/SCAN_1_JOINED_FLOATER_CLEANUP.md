# Scan 1 joined floating-splat cleanup

The previous photoreal appearance showed translucent streaks in front of chairs, monitors and the walking camera. Identical-view renders revealed that the streaks persisted with the estimated room fills disabled. Rays from 406 registered iPhone views and the scanned mesh identified unsupported foreground Gaussians. Tests also checked the outer ends of large Gaussian axes, since a real surface can have a footprint extending into empty space.

The selected SPZ removes 16,412 of 3,567,817 splats and shortens 4,607 axes on 4,545 surviving splats. The installed appearance contains 3,551,405 splats. Its SHA-256 is `aeedf0f5bb0005f98e35b57545151dd7004ea1ce91265b7843b678db9b94e876`. Quantized positions, orientations, opacities and all colour coefficients were compared byte for byte for every survivor. Every unselected axis retained its original scale.

## Evidence and selection

The sensor test required confident, locally consistent returns beyond a proposed foreground point. Nearby returns and matching scanned surfaces protected real objects. For more distant regions, multiple camera directions, registered photo variation and visibility against scanned triangles supplied additional evidence. Walkable-camera sight lines are computed estimates. The aisle-specific rule also required separation from measured LiDAR points and mesh triangles. It preserved small splats whose only adverse evidence came from those walking probes. The estimated room backing remains separately identified in the package.

Seven candidates were compared on 19 development photos, ten fixed walking views and ten additional walking positions aimed at diagnosed clusters. The latter deliberately concentrate on problematic locations. A more aggressive candidate reduced foreground haze further but lost measured-depth agreement. The selected candidate and acceptance checks were frozen before opening 15 different reserved views once and retiring them. Earlier retired sets and the historical final block stayed closed. The base model's original training used the full capture.

| Measurement | Previous | Cleaned |
| --- | ---: | ---: |
| Pixels with visible premature opacity on 10 targeted walking views, evaluated against scanned triangles | 38.35% | 27.88% |
| Pixels with visible premature opacity on 15 reserved views, evaluated against confident LiDAR | 1.095% | 0.982% |
| Mean premature opacity on reserved views | 0.00579 | 0.00541 |
| Reserved-view edge F1 | 0.4738 | 0.4770 |
| Reserved-view PSNR | 15.518 dB | 15.500 dB |
| Reserved-view LPIPS | 0.47771 | 0.47827 |
| Reserved-view pixels below 50% total opacity | 0.00101% | 0.00154% |

The opacity check renders only foreground splats in a series of depth slices. A tested pixel counts when their cumulative opacity exceeds 10% before the measured surface, allowing clearance for registration error. All eight frozen checks passed. Some haze and softness near reflective furniture remain visible.

## Release checks

The cleanup is an opt-in, versioned room recipe bound to the exact parent SPZ. The normal Studio worker rebuilds the selected bytes before installing them. Only the packaged SPZ and its public manifest entry are needed by the viewer. The previous asset, edit table, restricted evidence and pre-install metadata are kept in the private run history. The mesh, scale, camera frame, navigation and POIs are preserved.

The installed SPZ is 63,261,476 bytes. All 26 preserved file hashes matched. Both the installed manifest and a clean package rebuild passed IF-13 asset verification. To undo this release, restore the four metadata files in the private `appearance_versions/floater-aeedf0f5bb00/installation-2nxob3ek` snapshot to their project, texture, package and job-status locations.

Desktop Edge loaded the replacement SPZ, walked with keyboard input, switched to the mesh and back, and captured the same desk-aisle camera used before installation. A 390 × 844 touch viewport opened the replacement by default and moved through the room with the touch controls. Neither session reported a scene error.

47 focused Python tests and all 52 web tests passed, with zero skipped. Hardware was Windows, an Intel Core i7-13620H and a GeForce RTX 4050 Laptop with 6 GB VRAM. The existing gsplat environment provided the renderer. The full Python suite, independent recapture and a physical handset were not exercised.
