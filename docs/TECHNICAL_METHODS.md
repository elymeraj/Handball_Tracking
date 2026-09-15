# Technical methods

This page explains why each method is used, what it produces, and where its
estimates can fail. The illustrations for Kalman filtering and projective
geometry come from Wikimedia Commons; their sources are credited below.

## Detection and pose

Three YOLOv8 checkpoints run independently because their tasks and useful input
resolutions differ:

- the people detector produces `Goalkeeper`, `Player`, and `Referee` boxes;
- the ball detector produces small ball candidates at 800-pixel inference size;
- the court pose model produces one court box and 37 labeled landmarks.

A detector output is a measurement for one frame. It does not yet contain a
persistent identity, physical position, or proof of an event.

## ByteTrack: connect boxes across frames

YOLO detects a box in each frame but does not name the athlete. ByteTrack gives
boxes **scene-local track IDs** by comparing new detections with tracks already
present. It uses two association passes:

| Pass | Which detections? | Why? |
|---|---|---|
| 1 | Strong boxes | Match clearly visible people to their expected locations. |
| 2 | Weaker boxes | Let an unmatched existing track survive a brief occlusion when the weak box fits its motion. |

For example, track `#18` may be partly hidden and receive a low detector score.
If its weak box appears near the predicted location, pass 2 can keep `#18`
instead of immediately losing it. A weak box is not automatically accepted as a
new player. The project uses the ByteTrack implementation in Supervision; see
the [ByteTrack paper](https://arxiv.org/abs/2110.06864) for the association
method. The sample produces 76 person tracklets across three scenes, but the
datasets contain no identity labels for measuring tracking accuracy.

## Kalman filter: predict, then correct

![Wikimedia diagram of Kalman prediction and update](assets/kalman_wikimedia.png)

Source: [Petteri Aimonen, *Basic concept of Kalman filtering*, Wikimedia
Commons (CC0)](https://commons.wikimedia.org/wiki/File:Basic_concept_of_Kalman_filtering.svg).
The only adaptation is a white background for legibility. In the illustration,
`x̂` is the estimated state (such as position and velocity), `P` expresses its
uncertainty, and `y` is a new measurement.

ByteTrack's Kalman model estimates where a person box should appear **before**
the next frame's detection arrives. Then it corrects that estimate using a
matching detector box. A one-dimensional analogy makes the two steps easier to
read:

```math
p_{\mathrm{predicted}} = p_{\mathrm{previous}} + v\,\Delta t
```

```math
p_{\mathrm{updated}} = p_{\mathrm{predicted}} + K\,(m-p_{\mathrm{predicted}})
```

Here `p` is position, `v` is estimated speed, `Δt` is elapsed time, `m` is the
new measured position, and `K` is how much the new measurement should influence
the estimate. In this simple scalar example, a prediction of 10 pixels, a new
measurement of 14 pixels, and `K = 0.25` give an updated position of 11 pixels.
The actual tracker also models box dimensions and uncertainty with matrices;
the [Kalman filter article](https://en.wikipedia.org/wiki/Kalman_filter) gives
the full derivation. The **ball does not use this Kalman tracker**.

The ball follows a separate lightweight track. Candidate boxes are scored using
confidence and distance from the expected position. Short gaps use bounded
constant-velocity prediction; longer gaps become explicitly missing. Predicted
ball positions never count as observed event or possession evidence.

## Homography and RANSAC

![Wikimedia illustration of corresponding points under perspective](assets/homography_wikimedia.png)

Source: [Krishnavedala, *Projection geometry*, Wikimedia Commons
(CC0)](https://commons.wikimedia.org/wiki/File:Projection_geometry.svg).
The only adaptation is a white background for legibility. Read the lower A–D
as four painted court marks and the upper A′–D′ as where those same marks appear
in the camera view. This is an illustration of correspondence, not a calibration
from the sample match.

The floor is represented as a 40 × 20 metre rectangle. Broadcast perspective
makes the same rectangle appear slanted and compressed in image pixels. A
**homography** is the 3 × 3 perspective mapping between those two flat views:

```math
\begin{bmatrix}u\\v\\1\end{bmatrix}
\sim H\begin{bmatrix}x\\y\\1\end{bmatrix}
```

`(x, y)` means court metres; `(u, v)` means image pixels; `H` maps **court →
image**. The `∼` means the two vectors describe the same point after dividing
by a scale. The inverse mapping `H⁻¹` takes a detected player's foot point from
pixels to the tactical map. It also takes at least four correctly matched,
non-collinear court landmarks to fit `H`; the pipeline uses more when available.
The same `H` draws court lines over the broadcast image.

RANSAC repeatedly fits candidate homographies and retains landmark pairs whose
pixel reprojection error is within the configured threshold. A fitted matrix is
accepted only if it also passes checks for:

- minimum inlier count and ratio;
- reprojection root mean squared error;
- landmark area and non-collinearity;
- expected court orientation;
- convex projected court boundary;
- numerical conditioning and projective-horizon safety;
- a valid image/court intersection for the camera footprint.

OpenCV's [homography tutorial](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html)
describes the planar transformation, and its
[planar-object example](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html)
shows `findHomography`, RANSAC, and perspective transformation together.
The [homography overview](https://en.wikipedia.org/wiki/Homography_(computer_vision))
explains the general projective mapping; here the two planes are the painted
court and its image in one camera view.

The position used for a person is the bottom center of the bounding box, which
approximates floor contact. The ball uses the box center, so its mapped court
position is a planar estimate whenever the ball is airborne. On the complete
sample, accepted calibration yields court coordinates for 738 of 803 frames.
During the remaining frames the map deliberately shows no metric players.

## Optical flow and scene changes

A valid manual or pose-based homography becomes an anchor. Shi–Tomasi features
are selected inside the visible court while masking people boxes. Pyramidal
Lucas–Kanade optical flow follows those points into the next frame. Forward and
backward consistency, tracking error, RANSAC support, and homography geometry
must all pass before the propagated map is accepted.

This provides smooth calibration between reliable pose detections without
trusting a stale matrix indefinitely. Fresh validated pose maps correct drift.
The [OpenCV optical-flow tutorial](https://docs.opencv.org/5.0/tutorials/others/optical_flow.html)
explains the Lucas–Kanade assumptions and point-tracking interface.

The scene-change detector compares compact grayscale frames. A hard broadcast
cut resets person tracks, ball motion, calibration, possession, events, and
rendered trails. A new scene receives metric positions only after a new valid
calibration anchor is available.

## Possession and event evidence

Possession is a temporal state machine rather than a frame label. It combines
ball-to-player distance, ball speed, confirmation time, release delay, and a
switch margin. The exported state is always one of `possessed`, `free`, or
`uncertain`.

The event subsystem evaluates observed, calibrated evidence for possible shots,
goal-line crossings, goalkeeper saves, carrier changes, and optional contact
cues. Every candidate records its source frame, timestamp, related track IDs,
confidence, and evidence fields. These outputs support review and experimentation;
they are not presented as validated referee decisions.

## Measurements and estimates

| Output | Meaning |
|---|---|
| Detector box/keypoint | Direct model measurement for one image |
| Person track ID | Scene-local temporal association |
| Predicted ball | Bounded motion estimate during a short detection gap |
| Homography inliers/RMSE | Fit diagnostics in image pixels |
| Court coordinate | Planar projection available only with valid calibration |
| Camera footprint | Image boundary intersected with the court plane |
| Possession/event state | Temporal rule output requiring review |

[Notebook 05](../notebooks/05_technical_methods.ipynb) contains executable
Kalman and homography examples. [CALIBRATION.md](CALIBRATION.md) documents the
exact acceptance and fallback logic, while [RESULTS.md](RESULTS.md) reports the
measured behavior on the complete sample.
