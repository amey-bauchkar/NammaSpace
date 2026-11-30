# Latest room: forensic report

Room: living / dining room captured 2026-11-29 17:39 with an iPhone 17 Pro Max (Polycam LiDAR mode, one pass).
Project `projects/3d-scan-2026-11-29-20-45-20261129-23d387`, run `run-20261129-204539-417d`.

## What the recording shows

- Source: `WhatsAppVideo2026-11-30at5.33.09AM-ezgif-split.zip`, 150 JPEG frames, 1918 x 1026, in time order
  (`ezgif-frame-001` ... `150`), extracted to `scratch/latest-room-frames/` (private).
- Representation on screen: the photoreal Gaussian splat. The HUD reads "photoreal · 1.58 M splats", which is the
  packaged `90_package/scene/splat.spz` (1,581,194 splats, compressed from the trained 1,968,568-splat
  `65_splat/room.ply`). It is not the mesh fallback.
- Frame rate shown: 84-153 fps.

| Frames | Region | What is visible |
|---|---|---|
| 001-030 | Start view, looking down the entrance passage | The whole view is smeared streaks: the viewer starts close to walls that few photos saw from there |
| 041-060 | Ceiling over the TV wall, arch, wardrobe | Mottled, hazy ceiling; a floating blob near a ceiling fitting; the arch edges dissolve into streaks; marble TV wall and wardrobe panels lose their texture |
| 060-110 | Dining table and chairs | Chairs doubled and smeared (two outlines, dark streaks between legs); tabletop marble smeared |
| 110-125 | Sofa, armchair, console table | Mostly clean: these surfaces were photographed close and often |
| 125-150 | Ceiling track light and wall | The black track light is broken into dashed, doubled segments; soft wall shading bands |

## Measured stages (39 development photos, never used to choose anything else)

The old model trained on all 802 photos, so these photos were in its training set: the numbers flatter it.

| Stage | PSNR as given | PSNR, colour fitted | PSNR, camera fitted | LPIPS (colour fitted) | Sharpness vs photo |
|---|---|---|---|---|---|
| Trained PLY (1.97 M) | 19.90 | 23.03 | 27.01 | 0.378 | 0.56 |
| Packaged SPZ (1.58 M) | 19.89 | 22.72 | 26.20 | 0.395 | 0.54 |
| SPZ without the opacity filter (1.97 M) | 19.89 | 22.73 | 26.21 | 0.395 | 0.54 |

- The 4 dB gap between "colour fitted" and "camera fitted" says the stored camera positions are off for the model.
- Export: the opacity filter removes nothing that matters. Rounding the view-dependent colour (spherical harmonics)
  to 4-5 bits causes the entire export loss; with 8 bits the SPZ matches the PLY (field-by-field test,
  `runs/jana/spz_fields.py`). Fixed in `src/namma/studio/splat_spz.py`.

## Capture facts (measured from the files)

- 802 keyframes, 1024 x 768 (sensor 1920 x 1440, downsized by Polycam), one tracking segment, 653 s, 101 m walked.
- ISO median 3200 (5th percentile 1268), exposure 1/625 s: dim room, short exposures, visible sensor noise. Polycam's
  own report: 79 % of frames dim, 172 frames with limited ARKit world mapping, 181 with few tracking features.
- Median distance to surfaces 1.17 m; the camera moved 1.8 m vertically.
- LiDAR depth 256 x 192 with confidence on every frame; ARKit anchor corrections (`anchor_updates/`) present in the raw
  zip but not used by the Studio route.

## Camera positions: the main cause

- Studio's LiDAR route forced "fine_tuned" poses for this dense scan (`splat_lidar.make_photoreal`). Its COLMAP
  refinement moved photos a median 10 cm (90th percentile 27 cm, max 39 cm) and turned them up to 9 degrees, then fitted
  one similarity back (`capture/poses/report.json`). The trained splat needed a further 10 cm ICP shift to meet the
  mesh and only 44 % of it lies within 5 cm of the mesh (`65_splat/align.json`).
- The capture check had already flagged the LiDAR as not sitting on the mesh (53 % within 2 cm).
- Ghosted chairs and the dashed, doubled track light are what inconsistent camera positions produce: the same edge
  is placed in two places by different photos.

Pose test and results: see RECONSTRUCTION_FIXES_AND_EXPERIMENTS.md.
