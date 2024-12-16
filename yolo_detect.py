from ultralytics import YOLO

#model = YOLO('yolov8x')

#results = model.predict('input_videos/video1.mp4', save = True)
#print(results[0])
'''
model = YOLO('models/best_ball.pt')

results = model.predict('input_videos/dan_fr_sh1.mp4', conf = 0.2, save = True)
print(results)

print("=====================================")

for box in results[0].boxes:
    print(box)
'''
# Charger le modèle entraîné pour la détection des keypoints
model = YOLO('models/best_keypoints.pt')

# Prédictions sur une vidéo
results = model.predict('input_videos/video2.mp4', conf=0.2, save=True, save_txt=True)

# Afficher un résumé des résultats
print(results)

print("=====================================")

# Boucler sur chaque frame pour extraire les keypoints
for frame_idx, result in enumerate(results):
    print(f"Frame {frame_idx + 1}")
    for keypoints in result.keypoints:
        print(f"Keypoints: {keypoints.xy}")