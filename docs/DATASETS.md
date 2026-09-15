# Datasets and provenance

The project uses three task-specific Roboflow datasets. Their manifests,
attribution, schemas, split counts, and audit results are versioned in the
repository. Image and label folders are downloaded from Roboflow when evaluation
or training is required.

| Task | Roboflow version | Train | Validation | Test | Export dimensions |
|---|---|---:|---:|---:|---|
| People | [Handball Player Detection v2](https://universe.roboflow.com/project-k1mun/handball_player_detection/dataset/2) | 852 | 112 | 102 | 640 × 640 |
| Ball | [handball-ballon v13](https://universe.roboflow.com/handballdetection/handball-ballon/dataset/13) | 972 | 121 | 120 | 800 × 450 |
| Court | [handball-pitch-points v6](https://universe.roboflow.com/handball-mn0d6/handball-pitch-points/dataset/6) | 462 | 58 | 58 | 640 × 640 |

![Examples from the three labeled datasets](assets/dataset_examples.jpg)

`reports/dataset_inventory.json` records the scanned image dimensions, class
instances, label presence, landmark visibility, and exact split overlaps. Every
audited image had a corresponding label file, no malformed annotation rows were
found, and no exact image duplicates occurred across train, validation, and test
splits. Nearby video frames may still be visually similar.

## Dataset selection

The checkpoints and local manifests identify the versions above:

- `best.pt` corresponds to player detection v2;
- `best_ball_fin_53.pt` corresponds to ball detection v13;
- `best_keypoints.pt` corresponds to court keypoints v6.

The [player model page](https://app.roboflow.com/project-k1mun/handball_player_detection/models)
belongs to the same player project and may require workspace access. The
[Victor Collado court v8 dataset](https://universe.roboflow.com/handballdetectionvictorcollado/handball-keypoint-detection/dataset/8)
is a useful alternative dataset, but it is not the export identified by the
included court checkpoint.

The retained dataset attribution files declare CC BY 4.0. Preserve upstream
attribution and verify the rights to any source match video before redistributing
dataset images.

## Preprocessing and labels

People and court exports apply EXIF auto-orientation and stretch images to
640 × 640. The ball export fits images within 800 × 800 and produces 800 × 450
frames. Model inference follows the same task-specific sizes: 640 for people,
800 for the ball, and 640 for court pose.

The court task contains one `pitch` object class with 37 keypoints. Its manifest
therefore uses:

```yaml
names: [pitch]
nc: 1
kpt_shape: [37, 3]
```

Horizontal flipping is disabled for court retraining because a valid landmark
permutation is not available. Applying a flip without swapping left/right
landmark identities would create inconsistent labels.

## Local download layout

Export each listed version in YOLOv8 format and keep its generated directory
inside the matching manifest folder:

```text
training/Handball_Player_Detection-2/Handball_Player_Detection-2/{train,valid,test}
training/handball-ballon-13/handball-ballon-13/{train,valid,test}
training/handball-pitch-points-6/handball-pitch-points-6/{train,valid,test}
```

The folders are ignored by Git. The scripts resolve these paths to
absolute dataset locations and raise a clear error when a required export is not
installed. Inference with the included checkpoints does not require a Roboflow
account or API key.

## Reproduce the audit and evaluation

```bash
python scripts/evaluate_models.py --audit-only
python scripts/evaluate_models.py --model all --split test
```

These datasets contain detection and pose annotations. They do not contain
person track identities, surveyed metric positions, possession labels, or
goal/save/foul annotations, so those downstream tasks require separate ground
truth for quantitative evaluation.
