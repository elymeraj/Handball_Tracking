from ultralytics import YOLO
import supervision as sv
import numpy as np
import pickle
import os
from utils import get_center_of_bbox, get_bbox_width
from filterpy.kalman import KalmanFilter


class BallTracker:
    def __init__(self, ball_model_path):
        """
        initialiser yolo pour le ballon et le filtre de Kalman pour le suivi
        """
        print("modele YOLO pour le ballon...")
        self.ball_model = YOLO(ball_model_path)
        self.tracker = sv.ByteTrack()  
        # 4 etats (x, y, vx, vy) et 2 mesures (x, y)
        self.kalman_filter = KalmanFilter(dim_x=4, dim_z=2)  

        # la matrice de transition : meilleure prédiction avec la vitesse
        self.kalman_filter.F = np.array([
            [1, 0, 1, 0],  # x depend de x + vx
            [0, 1, 0, 1],  # y depend de y + vy
            [0, 0, 1, 0],  # vx const
            [0, 0, 0, 1]   # vy const
        ])
        self.kalman_filter.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
        self.kalman_filter.Q = np.eye(4) * 0.1  
        self.kalman_filter.R = np.eye(2) * 0.5 

        self.previous_position = None
        print("ballon suivi prêt")

    def detect_ball(self, frames, batch_size=20):
        """
        Divise les frames en lots etdetecte le ballon dans chaque lot
        """
        detections = []
        for i in range(0, len(frames), batch_size):
            print(f"traitement batch {i // batch_size + 1}")
            detections_batch = self.ball_model.predict(frames[i:i + batch_size], conf=0.6)
            detections.extend(detections_batch)
        return detections

    def interpolate_short_lacunes(self, tracks):
        """
        interpole juste les lacunes courtes de 1 à 2 frames dans lestrajectoires
        """
        interpolated_tracks = []
        for track in tracks:
            interpolated_track = {}
            for track_id, positions in track.items():
                if len(positions) > 2:
                    #interpolation pour les lacunes tres courtes
                    valid_positions = [pos for pos in positions if pos is not None]
                    if len(valid_positions) >= 2:
                        interpolated_track[track_id] = positions
            interpolated_tracks.append(interpolated_track)
        return interpolated_tracks

    def get_ball_tracks(self, frames, read_from_stub=False, stub_path=None):
        """
        fait la détection et le suivi du ballon en combinant byteTrack et kalman
        """
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                tracks = pickle.load(f)
            return tracks

        print("detection du ballon...")
        ball_detections = self.detect_ball(frames)

        tracks = {
            "ball": [{} for _ in frames],
        }

        print("Combinaison des détections pour suivi...")
        for frame_num, ball_detection in enumerate(ball_detections):
            ball_supervision = sv.Detections.from_ultralytics(ball_detection)
            detection_with_tracks = self.tracker.update_with_detections(ball_supervision)

            if detection_with_tracks:
                for detection in detection_with_tracks:
                    bbox = detection[0].tolist()
                    self.kalman_filter.update([bbox[0], bbox[1]])
                    track_id = 1
                    tracks["ball"][frame_num][track_id] = {"bbox": bbox}
            else:
                #kalman pour prediresi aucune détection
                predicted = self.kalman_filter.predict()
                predicted_bbox = [predicted[0], predicted[1], predicted[0] + 10, predicted[1] + 10]  # Taille arbitraire
                track_id = 1
                tracks["ball"][frame_num][track_id] = {"bbox": predicted_bbox}

        # interpolation pour les courtes lacunes
        tracks["ball"] = self.interpolate_short_lacunes(tracks["ball"])

        if stub_path is not None:
            with open(stub_path, "wb") as f:
                pickle.dump(tracks, f)

        return tracks
