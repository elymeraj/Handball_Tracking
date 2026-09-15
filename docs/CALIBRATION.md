# Court calibration and its limits

## Coordinate convention

The canonical court is 40 m long and 20 m wide. `(0, 0)` is the far-left court
corner in the diagram; x increases toward the right goal and y toward the near
touchline. Goals span y=8.5 to 11.5. The court definition draws touchlines,
goal lines, halfway line, 6 m goal-area arcs, dashed 9 m arcs, 7 m penalty marks,
and 4 m goalkeeper marks. Geometry follows the [IHF court specification](https://www.ihf.info/sites/default/files/2024-07/09A%20-%20Rules%20of%20the%20Game_Indoor%20Handball_E_0.pdf).
The line centre geometry ignores centimetre-scale painted-line thickness.

`configs/court_landmarks.yaml` is the authoritative mapping of the 37 YOLO label
indices. The mapping was verified by overlaying indices on labeled images of
both court halves. ID 8 is the far halfway intersection, ID 9 the centre, ID 22
the far-right corner, and ID 15 the left 4 m mark.

The four centre-circle/logo edge annotations (IDs 11-14) vary between venues
and are excluded from fitting. Some curved-line transition annotations are approximate;
RANSAC rejects inconsistent points, but cannot eliminate systematic labeling
error. The mapping is a documented reconstruction, not an independently
surveyed ground-truth court model.

## Automatic pose mode

Every frame is processed by the pose checkpoint. Court input is stretched to
640 square to match its dataset export. The selected court detection supplies
37 coordinate/confidence triples, which are rescaled to original-frame pixels.
Low-confidence, absent, nonfinite, and off-image landmarks are excluded.

A court-to-image homography is fitted with OpenCV RANSAC in **pixel units**.
The fit needs at least six inliers (four is the mathematical minimum), sufficient
image area, non-collinear correspondences, an inlier ratio of at least 0.55,
and an inlier RMSE below 8 pixels. Ill-conditioned, orientation-reversing,
non-convex, or projective-horizon-crossing full-court maps are rejected.
Inverting the accepted matrix gives image-to-court
projection. The implementation records residuals, correspondence count, fit age,
status, and both matrices for every frame.

The court checkpoint metadata records `fliplr=0.5`, while the landmark schema
does not provide a valid left/right permutation. The model can therefore label
the right end of the court with left-end IDs. A reflected-label hypothesis is
evaluated and recorded explicitly; it must satisfy the same geometry and
orientation checks. This does not make every pose estimate reliable.
Automatic pose-only calibration fails on many frames in video2. A pose map is
reused for at most two frames; scene cuts, large camera jumps or expiry
invalidate it. The demonstration combines valid pose anchors with optical flow.
No metric coordinates are exported when both sources are unavailable.

## Hybrid calibrated demonstration

`configs/demo_video2_calibration.yaml` contains six approximate manual image
measurements from **video2, frame 0, 1920 x 1080**: two court-boundary points,
one 9 m sideline intersection, the 4 m mark, and both 7 m mark endpoints. This
seed is selected with `--calibration`; it is never silently applied to other
videos. The file validates its source video path, frame and resolution.

Following the seed, the pipeline tracks court texture with pyramidal optical
flow, verifies forward/backward consistency, masks person boxes, and estimates
frame-to-frame motion with RANSAC. Court points inherited from the previous map
are refitted to current pixels. Lost optical flow or a scene cut invalidates the
map. Each accepted flow frame has a fresh motion estimate; the seed is not held
unchanged while the camera moves. Accumulated drift remains possible. After
flow loss or a detected shot change, the pipeline uses a fresh or briefly reused
pose-model map only when it passes the same validation rules. That pose map
re-anchors optical flow, and later fresh pose maps correct accumulated drift.
Video2's normalized thumbnail-change test detects cuts at frames 251 and 702;
all tracking, calibration, possession, event, and trail state resets there.
This hybrid raises projection availability without treating bad pose estimates
as valid or relabeling them as manual calibration.

A seed fitting residual measures agreement with the six approximate measurements.
An optical-flow residual measures consistency with prior projected texture.
**Neither is an independent court-coordinate accuracy metric.** Visual overlay
review remains necessary. The demonstration's mint court lines approximately
follow the source markings; residual misalignment and perspective/annotation
error remain visible. No centimetre-level accuracy is claimed.

## People, ball, inverse overlay and camera footprint

People are projected at their box bottom-centre, approximating foot contact.
The ball uses its box centre. Person projections outside the court are suppressed;
the ball gets a 1.5 m margin to preserve possible goal-line crossings. Aerial
ball positions cannot be recovered in 3D from a court homography. Their metric
locations, speeds, possession distances and goal candidates are approximations.

Canonical lines are projected back into the video with the court-to-image map.
The side panel is rendered from metric coordinates only. It includes short
observed trajectories, IDs, semantic types, and a ball marker. Predicted short
ball gaps are drawn as predictions; they do not contribute observed trails or
event evidence.

The camera footprint is the intersection of the court with the inverse image
rectangle. Homogeneous half-plane clipping handles frame boundaries near the
projective horizon without connecting corners through infinity. The footprint
is shaded on the mini-map and its metric vertices are exported in
`calibration.jsonl`. It can be disabled in visualization settings.

## Reproducible visual checks

Notebook 03 shows landmark predictions, calibration rejection, seed fitting,
round-trip projection, inverse line overlay, and the clipped camera footprint.
Notebook 04 shows projected trajectories and an observed ball example. Notebook
05 explains every technical stage, including ByteTrack's Kalman motion model.
Tests
verify known projective transforms, inverse transforms, outlier rejection,
collinearity rejection, stale-map expiry, and footprint clipping. These tests
validate the implementation; they do not establish model accuracy on new matches.
