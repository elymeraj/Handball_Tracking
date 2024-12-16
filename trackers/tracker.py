from ultralytics import YOLO
import supervision as sv
import numpy as np
import pickle
import os
from utils import get_center_of_bbox, get_bbox_width
import cv2
from .ball_track import BallTracker  # Import du nouveau fichier pour le ballon


class Tracker:
    
    def __init__(self, player_model_path, ball_model_path):
        """
        Initialise les modeles YOLO pour les joueurs et gardiens.
        """
        print("chargement des modeles YOLO en cours...")
        self.player_model = YOLO(player_model_path)  
        self.tracker = sv.ByteTrack()  #  le tracker pour les joueurs
        print("Modèles chargés avec succès.")

        #suivi pour le ballon
        self.ball_tracker = BallTracker(ball_model_path)

    def detect_frames(self, frames, model, batch_size=20):
        """
        traite les frames par lots et detecte les objets dans chaque lot
        """
        detections = []
        for i in range(0, len(frames), batch_size):
            print(f"traitement batch {i // batch_size + 1}")
            detections_batch = model.predict(frames[i:i+batch_size], conf=0.6)
            detections.extend(detections_batch)
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        """
        Gère les détections et le suivi des objets.
        """
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                tracks = pickle.load(f)
            return tracks

        print("Détection des joueurs et gardiens...")
        player_detections = self.detect_frames(frames, self.player_model)

        tracks = {
            "players": [{} for _ in frames],
            "goalkeepers": [{} for _ in frames],
            "ball": [{} for _ in frames],
        }

        print("Combinaison des détections pour suivi des joueurs...")
        for frame_num, player_detection in enumerate(player_detections):
            cls_names = player_detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}

            # Convertir les détections en format Supervision
            player_supervision = sv.Detections.from_ultralytics(player_detection)

            # Suivi des objets détectés
            detection_with_tracks = self.tracker.update_with_detections(player_supervision)

            # Ajouter les objets suivis au dictionnaire des tracks
            for detection in detection_with_tracks:
                bbox = detection[0].tolist()
                class_id = detection[3]
                track_id = detection[4]

                if class_id == cls_names_inv["Player"]: 
                    tracks["players"][frame_num][track_id] = {"bbox": bbox}
                elif class_id == cls_names_inv["Goalkeeper"]:  
                    tracks["goalkeepers"][frame_num][track_id] = {"bbox": bbox}

        # Traiter le ballon avec le nouveau tracker
        ball_tracks = self.ball_tracker.get_ball_tracks(frames, read_from_stub, stub_path)

        # Fusionner les pistes du ballon
        for frame_num, ball_track in enumerate(ball_tracks["ball"]):
            tracks["ball"][frame_num] = ball_tracks["ball"][frame_num]

        return tracks

    def draw_ellipse(self, frame, bbox, color, track_id=None):
        """
        Dessine une ellipse sur le joueur avec une ID optionnelle.
        """
        y2 = int(bbox[3])
        x_center, _ = get_center_of_bbox(bbox)
        width = get_bbox_width(bbox)

        cv2.ellipse(
            frame,
            center=(x_center, y2),
            axes=(int(width), int(0.35 * width)),
            angle=0.0,
            startAngle=-45,
            endAngle=235,
            color=color,
            thickness=2,
            lineType=cv2.LINE_4
        )

        if track_id is not None:
            rectangle_width = 40
            rectangle_height = 20
            x1_rect = x_center - rectangle_width // 2
            x2_rect = x_center + rectangle_width // 2
            y1_rect = (y2 - rectangle_height // 2) + 15
            y2_rect = (y2 + rectangle_height // 2) + 15
            
            cv2.rectangle(
                frame,
                (int(x1_rect), int(y1_rect)),
                (int(x2_rect), int(y2_rect)),
                color,
                cv2.FILLED
            )
            
            x1_text = x1_rect + 12
            if track_id > 99:
                x1_text -= 10
            
            cv2.putText(
                frame,
                f"{track_id}",
                (int(x1_text), int(y1_rect + 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0), 
                2
            )
        return frame

    def draw_triangle(self, frame, bbox, color):
        """
        Dessine un triangle pour représenter le ballon.
        """
        y = int(bbox[1])
        x, _ = get_center_of_bbox(bbox)

        triangle_points = np.array([
            [x, y],
            [x - 10, y - 20],
            [x + 10, y - 20]
        ])
        cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
        return frame

    def draw_annotations(self, frames, tracks):
        """
        Dessine des annotations sur les frames basées sur les pistes détectées.
        """
        annotated_frames = []

        for frame_num, frame in enumerate(frames):
            frame = frame.copy()

            # Dessiner les joueurs
            for track_id, player in tracks["players"][frame_num].items():
                color = (0, 191, 255)  # Couleur bleue claire             
                frame = self.draw_ellipse(frame, player["bbox"], color, track_id)

            # Dessiner les gardiens
            for track_id, goalkeeper in tracks["goalkeepers"][frame_num].items():
                color = (43, 247, 21)  # Vert clair pour les gardiens
                frame = self.draw_ellipse(frame, goalkeeper["bbox"], color, track_id)

            # Dessiner les arbitres
            for track_id, referee in tracks["referees"][frame_num].items():
                color = (255, 215, 0)  # jaune pour les arbitres
                frame = self.draw_ellipse(frame, referee["bbox"], color, track_id)

            # Dessiner le ballon
            for track_id, ball in tracks["ball"][frame_num].items():
                color = (0, 255, 0)  # Vert pour le ballon
                frame = self.draw_triangle(frame, ball["bbox"], color)

            annotated_frames.append(frame)

        return annotated_frames

    def reassign_ids(self, tracks, start_id=1):
        """
        Réassigne des IDs cohérents aux objets détectés, commençant par `start_id`.
        """
        id_mapping = {}
        current_id = start_id

        for frame_tracks in tracks:
            updated_tracks = {}
            for old_id, obj in frame_tracks.items():
                if old_id not in id_mapping:
                    id_mapping[old_id] = current_id
                    current_id += 1
                new_id = id_mapping[old_id]
                updated_tracks[new_id] = obj
            frame_tracks.clear()
            frame_tracks.update(updated_tracks)
        return tracks
