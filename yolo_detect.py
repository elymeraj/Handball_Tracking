from ultralytics import YOLO

model = YOLO('models/best_keypoints.pt')

results = model.predict('input_videos/video2.mp4', conf=0.2, save=True, save_txt=True)

print(results)


# Boucler sur chaque frame pour extraire les keypoints
for frame_idx, result in enumerate(results):
    print(f"Frame {frame_idx + 1}")
    for keypoints in result.keypoints:
        print(f"Keypoints: {keypoints.xy}")