# Measured results

The detection metrics use every image in each official local test split. Exact
checkpoint hashes, dependency versions, class-level values, and evaluation
settings are stored in the JSON reports under `reports/`.

## Official held-out detection results

Each model was evaluated on every image in its local official test split with
batch size 1 and its checkpoint training resolution.

![Held-out model performance](assets/model_performance.png)

| Model / task | Test images | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| People boxes, all classes | 102 | 0.9483 | 0.9613 | 0.9692 | 0.5302 |
| Ball boxes | 120 | 0.8114 | 0.5000 | 0.5814 | 0.2408 |
| Court box | 58 | 1.0000 | 1.0000 | 0.9950 | 0.9755 |
| Court keypoints | 58 | 0.9655 | 0.9655 | 0.9709 | 0.5162 |

People box results by class are:

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Goalkeeper | 0.9241 | 0.9785 | 0.9715 | 0.5511 |
| Player | 0.9520 | 0.9209 | 0.9630 | 0.5153 |
| Referee | 0.9688 | 0.9844 | 0.9730 | 0.5243 |

The ball test split contains 114 labeled ball instances and six valid empty
background images. Its 0.50 recall is the clearest downstream constraint:
missing ball observations interrupt possession and event evidence. The strong
court object box score does not imply reliable landmark identities or a valid
homography. Keypoint localization and the geometric checks remain separate.

Exact metrics, class rows, confusion matrices, checkpoint hashes, environment,
inference speed, and wall time are in:

- `reports/people_test_640_metrics.json`
- `reports/ball_test_800_metrics.json`
- `reports/court_test_640_metrics.json`

The reference CPU evaluation wall times were 478.65 seconds for people, 1010.68
seconds for ball, and 506.40 seconds for court. Model inference dominated those
runs.

## Full video2 end-to-end result

The final checked output is `output_videos/test_video2_full_final.mp4`, with
structured files under `outputs/test_video2_full_final/`. These generated paths
are intentionally ignored by Git. The source contains 803 frames at 1920 x
1080, approximately 25.031 FPS and 32.08 seconds. The output decodes as all 803
frames at 1920 x 720 and the matching frame rate. The byte-identical
`output_videos/handball_tracking_demo.mp4` copy is ready to attach to the future
GitHub release.

| Measurement | Result |
|---|---:|
| Frames with valid court calibration | 738 / 803 (91.91%) |
| Manual-seed frames | 1 |
| Optical-flow frames | 250 |
| Fresh validated pose-anchor frames | 93 |
| Pose-anchored optical-flow frames | 394 |
| Detected camera cuts / scene segments | 2 / 3 |
| Observed ball frames | 167 |
| Bounded predicted ball frames | 302 |
| Ball frames with court coordinates | 395 |
| Player / goalkeeper / referee observations | 8823 / 860 / 1402 |
| Distinct person tracklet IDs | 76 |
| Possession states | 109 free, 693 uncertain, 1 possessed |
| Event candidates | 0 |

The first full CPU run populated the explicit inference cache and took 5203.48
seconds, about 86.7 minutes or 0.154 processed frames/second. The final
cache-only render took 130.84 seconds, or 6.14 frames/second. Cache-only
speed is tracking, optical flow, analytics, export, and rendering throughput; it
is not model inference speed.

The final pipeline detects camera cuts at frames 251 and 702. It prefers the
video-specific seed for the first shot, then accepts pose anchors only after the
same inlier, residual, orientation, convexity, and projective-horizon checks.
Validated pose maps restart masked optical flow and later fresh maps correct
drift. Folded or inconsistent pose maps are rejected. Representative frames
throughout all three scenes were visually reviewed. The explicit unavailable
ranges are frames 251-256, 702-744, and 752-767 inclusive; these contain no
geometrically safe map and therefore show no metric players.

The run emits one brief possessed frame and no event candidate. The ball rarely
stays observed and close enough to one projected player for the configured
confirmation time. No supported goal, shot, save, or carrier transition occurs
in the available calibrated observations. Relaxing rules to force labels would
make the result less reliable.

## What these results do not measure

The local datasets contain no player track identities, independently surveyed
court coordinates, possession labels, or goal/save/foul annotations. Therefore
IDF1, MOTA, HOTA, metric-position error, possession accuracy, and event accuracy
cannot be reported from these exports. Ball height is also unavailable, so the
planar ball projection cannot establish a complete goal-line crossing.
