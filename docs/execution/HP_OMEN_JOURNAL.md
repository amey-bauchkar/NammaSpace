# HP Omen engineering journal (decisions that need explanation)

- **Splat environment replaced.** The pinned cu124 build has no RTX 5060 support. gsplat was compiled from source for
  torch 2.7.1+cu128 with the user's approval; the old environment is kept.
- **Pose graph instead of global SfM.** The match graph connected 2,857 of 2,860 photos, yet COLMAP global_mapper gave
  33 % LiDAR agreement: identical furniture produces confident false links. LiDAR gives each pair a metric relative
  pose, so false links can be rejected against ARKit's (accurate) rotation and a loose position bound.
- **Bundle adjustment chosen over the LiDAR-best poses.** LiDAR slightly preferred the pose graph; held-out renders
  clearly preferred bundle adjustment (LPIPS 0.550 vs 0.600). Rendering is the objective.
- **Held-out placement without pixels.** Held-out photos take the interpolated correction of their time neighbours.
- **Project copy instead of rebuild.** The lab projects ship only their packages, so the splat is swapped inside a copy
  and every other file is hash-checked.
- **SH degree 1 for the full room.** Memory; relies on the earlier journal's "no difference" on this lab.
- **Watchdog limit 6.0 -> 7.0 GB.** 6.0 GB stopped a healthy run (own peak 4.4 GB). The second hardware reset happened
  near 7.7 GB. The user was told.
- **Checkpoint suspicion, withdrawn.** Memory jumps coincided with checkpoint steps three times and were first blamed on
  the checkpoint code. Measurements on the real checkpoint showed saving allocates nothing. The source of the driver
  jumps is unidentified.
- **Combined-settings run abandoned.** It was interrupted by the second reset; the full run used the best single recipe
  (long training) instead of an unconfirmed combination.
- **Commits use a placeholder author** (Git has no identity on this machine); amend with
  `git commit --amend --reset-author` if wanted.
