# NYC ceiling visibility development audit

The NYC visibility probe projected 14 candidate cell centres across 10 connected regions into 960 eligible registered training views. Of 293 in-frame samples across 129 images, six had a nearby foreground track. Each cell retained 9–34 spatially spaced views after that veto. All 14 had substantial raw color disagreement (red-channel range 129–231 on an 8-bit scale). Exposure and illumination also affect this statistic. It is diagnostic only.

Inspection of the six private source crops for region 3, the region with the most spaced views at one cell, shows a wall junction and trim among the projections. This is evidence that an in-frame sample can land on another surface. None of the tested cells has a verified fixture exclusion or dense visibility mask. Zero patches qualified for Studio. The lamp has yet to be localized in reconstruction coordinates.

Reproduce with the workspace splat Python and the following arguments to scripts/nyc_ceiling_visibility.py (from the repository root).

    scratch/kaggle-nyc-prep projects/nyc-verified-model/project.json scratch/nyc-ceiling-visibility-v1

The private report.json includes model-frame cell centres, source pixels, spatial view groups, sample colors, and asset and input hashes. Ten JPG contact sheets show source pixels for a representative cell per region. The grid uses the previously reported NYC development plane with a fixed world-origin grid and training-track union. It yields 1,618 slab points and 239 occupied cells. Its discretization and support selection have not been verified identical to the earlier exploratory fit. This probe samples cell centres and does not certify visibility across their area.

One CPU audit completed on the local RTX 4050 workstation, with six report checks passed (inventory count, sampled-image exclusion, foreground veto membership, uniqueness, plane coordinates and abstention). GPU inference, browser layer comparison, masked-ceiling benchmark and independent evaluation were skipped. No final observation was opened. Per-region fixture masking, occlusion verification and color normalization remain outstanding. Reconstruct the light location from matched training views or a calibrated development render with reliable depth, then project fixture and wall masks over full candidate footprints before evaluating an appearance candidate.
