# Models and weight distribution

Inference uses exactly three custom checkpoints. They are versioned with Git
LFS for reproducible runs and total about 395 MiB. Generated checkpoints and
extra model variants are excluded so the repository contains only the runtime
weights.

| File | Purpose | Architecture | Input size | SHA-256 |
|---|---|---|---:|---|
| `models/best.pt` | Goalkeeper, player, referee boxes | YOLOv8x detect | 640 | `b7ac7461481486434532d6d7abfccfe65386e72ca6ec6b6db505ecbae4267cbc` |
| `models/best_ball_fin_53.pt` | Ball boxes | YOLOv8x detect | 800 | `9a278255240a5bdd49a3e669420533de77c5a7ba049a1cd8bec52b492fc81d05` |
| `models/best_keypoints.pt` | Court box and 37 keypoints | YOLOv8x pose | 640 | `a483b3748cad388b5916d0ded37081cdc9f3d8963bf4e744e628f27a07b9830e` |

The Roboflow URLs in `docs/DATASETS.md` establish dataset provenance. The
private player models page can help the owner inspect Roboflow training runs,
but it is not a stable public checkpoint download. Keeping the exact weights in
Git LFS makes the repository independent of account access and future model-page
changes.

For a code-only clone that skips all LFS downloads:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/elymeraj/Handball_Tracking.git
```

To fetch only the required runtime assets afterward:

```bash
git lfs pull --include="models/*.pt,input_videos/video2.mp4"
```

Training outputs and additional checkpoints stay outside the versioned runtime
assets unless they are deliberately promoted and documented.
