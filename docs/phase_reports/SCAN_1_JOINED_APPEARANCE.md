# Scan 1 joined unattended appearance trial

## Baseline

The shipped 59,183,350-byte SPZ contains 3,441,006 Gaussians. Its training metadata records 24,000 steps, three blocks and 1,501 photos. Nine package assets matched their manifest digests. The other two Scan 1 projects have identical raw archive hashes. The existing pose report used all 1,501 views. None of these sources establishes an independent final comparison for this room.

The new measured-depth check used raw ARKit intrinsics, poses, high-confidence sensor depth and the package transforms. On 171 usable training-view pairs, 92.93% of 40,011 depth comparisons agreed within 5%. These are consistency measurements on the capture. Device tracking supplies the scale. The original walkthrough passed ten browser checks including walking, fly mode and reset, plus its ten in-page checks.

## Development experiments

The regional trial used 210 fitting cameras. It identified 280 metre-sized cells observed sufficiently often and chose one from training residuals. It updated the base colour of 226 surface-supported Gaussians. No Gaussian met the broad-splat haze criteria. On 14 development cameras, the correction gained 0.00019 dB against the exported baseline in gsplat, below the 0.10 dB minimum. The 1,200-step reconstruction pilot produced 145,860 Gaussians and lost about 6.50 dB against the shipped baseline. Two of its development renders missed the opacity coverage threshold.

The longer run uses 759 training photos, 350,000 measured-depth seeds, 24,000 MCMC steps, a cap of 800,000 Gaussians and 640-pixel crops from the 1024 × 768 photos. Development rendering uses half-resolution images and the same camera pose for each model, without exposure or pose fitting. This first trial used blocked development selection from the first 90% of the trajectory and excluded its final 151 frames. Subsequent launches also exclude the repository's existing development block from fitting and reserve it for scoring. Scores from different protocols must be reported separately.

## Studio and recovery

The 24,000-step job completed in 1,474 seconds and reported 1.06 GiB peak allocated trainer GPU memory. It exported 800,000 Gaussians. The gsplat mean was 14.916 dB versus 18.122 dB for the shipped SPZ. The new model lost on all 14 views. All views cleared the minimum opacity threshold. A subsequent measured-surface and tile audit also rejected the new model for a local image regression. The regional edit passed the surface checks and fell short of the image improvement margin.

The normal Studio viewer rendered the shipped, regional and newly trained models at all 14 calibrated development poses and repeated the shipped control. Mean photo-match scores were 17.788, 17.788 and 15.044 dB respectively. The largest absolute per-view difference between the two shipped passes was 0.000050 dB. Median browser frame intervals were 6.9–7.0 ms at the fixed comparison resolution. The completed private result is attached to the Scan 1 joined run status. All original package digests matched after the experiment.

The opt-in **Run private appearance comparison** action on the run page trains and scores candidates, stages comparison manifests outside the project and renders them through the normal viewer on loopback. Evidence and job state live in ignored scratch storage. A new reconstruction carries the original metric camera frame into the package through the recorded transforms. Development evidence can retain a candidate privately. The shipped project remains active without independent evidence.

Subsequent quality jobs checkpoint training every 4,000 steps with a key covering the inputs, source, GPU, environment and profile. Restarting the comparison can pick up a compatible checkpoint. The worker handles cancellation and applies one smaller profile after an out-of-memory failure. A low-disk path decodes crops from the original JPEGs on demand. The mocked CPU rasterizer interruption test restored identical output and rejected a different fingerprint. Actual laptop power loss and GPU exhaustion have not been induced.

All reported training runs used the local NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB). The experiment used gsplat 1.5.3 and Torch 2.4.1 with CUDA 12.4. No private capture was uploaded. Case-level imagery, per-camera scores, job logs, candidate models and manifests are kept outside tracked documentation.

## Regression checks

Studio Python finished with 566 passed and 22 skipped. The web suite passed 52 tests. The isolated torch-environment interruption regression passed, and a separate real CUDA smoke run resumed from step 9 of 14. The gsplat installation was preserved. The protected Scan 1 walkthrough passed all six editing and measurement checks on a private physical copy, including creating and finding a POI, routing, measuring, and reloading after test calibration. The test copy alone received the synthetic calibration.

Earlier broad-suite attempts encountered fixture setup errors and the repository's low-disk import checks while training held its decoded-photo cache. The complete rerun passed after the cache was released. No new final observations were opened. Production promotion and physical accuracy on a new independent capture remain unverified.

## Second-capture Studio run

Clicking the new button on the Scan 2 run page launched an unattended worker against its own 1,599-frame capture. The worker selected 724 training photos and 20 development views across 19 viewpoint groups. It saved a rolling training checkpoint, completed 24,000 steps in 1,424.5 seconds, exported the candidate and exercised the normal walkthrough viewer. Two candidate views missed the minimum coverage threshold. Local tile quality also regressed. The shipped SPZ scored 15.36 dB in gsplat versus 11.24 for the candidate. Studio measured 15.31 versus 11.96 dB. The maximum per-view difference between the repeated browser controls was 0.000015 dB. The private status reached done and reported retention. Both original package snapshots still matched after both jobs.
