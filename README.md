# Handball Player and Ball Tracking

End-to-end computer vision pipeline for detecting and tracking handball players, goalkeepers, referees, the ball, and court keypoints in match videos.

The project covers dataset creation and annotation, YOLOv8 training, multi-object tracking, ball-trajectory processing, and homography-based projection onto a two-dimensional court.

## Pipeline

1. Detect players, goalkeepers, referees, and the ball with specialized YOLOv8 models.
2. Track players with ByteTrack.
3. Process the ball trajectory using interpolation and Kalman filtering.
4. Detect court keypoints.
5. Estimate a homography and project object positions onto a 2D handball court.
6. Export an annotated output video.

## Main features

- Separate detectors for people, ball, and court keypoints
- Player tracking with ByteTrack
- Ball-position interpolation and Kalman filtering
- Court calibration through keypoint detection and homography
- Cached detections to avoid recomputing expensive inference steps
- Training notebooks for the specialized YOLOv8 models

## Technologies

Python · YOLOv8 · PyTorch · OpenCV · ByteTrack · FilterPy · Kalman filter · Homography

## Project structure

```text
main.py                 Main video-processing pipeline
models/                 Trained YOLO model weights
training/               Model-training notebooks
trackers/               Tracking and Kalman-filter logic
utils/                  Video and bounding-box utilities
input_videos/           Example inputs and court images
output_videos/          Generated annotated videos
stubs/                  Cached detections
yolo_detect.py          Standalone YOLO inference script
```

## Installation

Python 3.8 or later is recommended.

```bash
git clone https://github.com/elymeraj/Handball_Tracking.git
cd Handball_Tracking

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\activate
```

## Run

```bash
python main.py
```

The annotated video is written to `output_videos/`. Input paths, output names, model paths, and processing options can be configured in `main.py`.

## Models and outputs

- `best.pt`: players, goalkeepers, and referees
- `best_ball_fin_53.pt`: optimized ball detector
- `best_keypoints.pt`: court-keypoint detector

Example output videos compare interpolation and Kalman-filter variants for the ball trajectory.

## Authors

- Eldis Ymeraj
- Redwan Omari

Developed as an academic computer vision project at the University of Caen Normandy.
