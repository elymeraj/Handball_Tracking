from ultralytics import YOLO
import supervision as sv
import numpy as np
import pickle
import os
from utils import get_center_of_bbox, get_bbox_width
from .kalman import KalmanFilter
import cv2
import pandas as pd

class Tracker:
    def __init__(self, player_model_path, ball_model_path):
        """
        initialise les modèles YOLO et les filtres de Kalman
        """
        print("chargement des modeles...")
        self.player_model = YOLO(player_model_path)  
        self.ball_model = YOLO(ball_model_path)  
        self.tracker = sv.ByteTrack()  
        self.kalman_filters = {
            "players": {},
            "goalkeepers": {},
            "referees": {},
            "ball": KalmanFilter()  
        }
        print("Chargement fini.")

    def interpolate_ball_positions(self, ball_positions):
        """
        interpole les positions manquantes du ballon
        
        Args:
            ball_positions (list): Liste des positions du ballon pour chaque frame.
        
        Returns:
            list: Liste mise à jour des positions du ballon avec les valeurs interpolées.
        """
        ball_positions = [x.get(1, {}).get('bbox', []) for x in ball_positions]

        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])

        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()  

        ball_positions = [{1: {"bbox": x}} for x in df_ball_positions.to_numpy().tolist()]

        return ball_positions

    def detect_frames(self, frames, model, batch_size=20):
        """
        divise les frames en lots et détecte les objets dans chaque lot
        """
        detections = []
        for i in range(0, len(frames), batch_size):
            print(f"traitement batch {i // batch_size + 1}")
            detections_batch = model.predict(frames[i:i + batch_size], conf=0.6)
            detections.extend(detections_batch)
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        """
        gere les détections et le suivi des objets
        """
        if read_from_stub and stub_path and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                return pickle.load(f)

        print("detection des joueurs, gardiens et arbitres...")
        player_detections = self.detect_frames(frames, self.player_model)

        print("ballon...")
        ball_detections = self.detect_frames(frames, self.ball_model)

        tracks = {
            "players": [{} for _ in frames],
            "goalkeepers": [{} for _ in frames],
            "referees": [{} for _ in frames],
            "ball": [{} for _ in frames],
        }

        for frame_num, (player_detection, ball_detection) in enumerate(zip(player_detections, ball_detections)):
            cls_names = player_detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}

            player_supervision = sv.Detections.from_ultralytics(player_detection)
            ball_supervision = sv.Detections.from_ultralytics(ball_detection)

            detection_with_tracks = self.tracker.update_with_detections(player_supervision)

            for detection in detection_with_tracks:
                bbox = detection[0].tolist()
                class_id = detection[3]
                track_id = detection[4]

                if track_id not in self.kalman_filters["players"]:
                    self.kalman_filters["players"][track_id] = KalmanFilter()

                x, y = get_center_of_bbox(bbox)
                kalman_state = self.kalman_filters["players"][track_id].predict()
                kalman_state = self.kalman_filters["players"][track_id].update((x, y))

                bbox[0] = kalman_state[0][0] - bbox[2] / 2
                bbox[1] = kalman_state[1][0] - bbox[3] / 2
                tracks["players"][frame_num][track_id] = {"bbox": bbox}

            #ballon - Filtre de Kalman
            for detection in ball_supervision:
                bbox = detection[0].tolist()
                x, y = get_center_of_bbox(bbox)
                kalman_state = self.kalman_filters["ball"].predict()
                kalman_state = self.kalman_filters["ball"].update((x, y))

                bbox[0] = kalman_state[0][0] - bbox[2] / 2
                bbox[1] = kalman_state[1][0] - bbox[3] / 2
                tracks["ball"][frame_num][1] = {"bbox": bbox}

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

            for track_id, player in tracks["players"][frame_num].items():
                color = (0, 191, 255)             
                frame = self.draw_ellipse(frame, player["bbox"], color, track_id)

            for track_id, goalkeeper in tracks["goalkeepers"][frame_num].items():
                color = (43, 247, 21) 
                frame = self.draw_ellipse(frame, goalkeeper["bbox"], color, track_id)

            for track_id, referee in tracks["referees"][frame_num].items():
                color = (255, 215, 0)  
                frame = self.draw_ellipse(frame, referee["bbox"], color, track_id)

            for track_id, ball in tracks["ball"][frame_num].items():
                color = (0, 255, 0) 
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




#version sans la filtre de kalman

'''
from ultralytics import YOLO
import supervision as sv
import numpy as np
import pickle
import os
from utils import get_center_of_bbox, get_bbox_width
import cv2
import pandas as pd

class Tracker:
    
    def __init__(self, player_model_path, ball_model_path):
        """
        initialise les modeles YOLO pour les joueurs et ballon
        """
        print("Chargement des modèles YOLO...")
        self.player_model = YOLO(player_model_path)  
        self.ball_model = YOLO(ball_model_path)  
        self.tracker = sv.ByteTrack() 
        print("chargement fini.")
    
    def interpolate_ball_positions(self, ball_positions):
        """
        interpole les positions manquantes du ballon
        
        Args:
            ball_positions (list): Liste des positions du ballon pour chaque frame.
        
        Returns:
            list: Liste mise à jour des positions du ballon avec les valeurs interpolées.
        """
        ball_positions = [x.get(1, {}).get('bbox', []) for x in ball_positions]

        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])

        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()  

        ball_positions = [{1: {"bbox": x}} for x in df_ball_positions.to_numpy().tolist()]

        return ball_positions
    
    def detect_frames(self, frames, model, batch_size=20):
        """
        divise les frames en lots et détecte les objets dans chaque lot
        """
        detections = []
        for i in range(0, len(frames), batch_size):
            print(f"Traitement batch {i // batch_size + 1}")
            detections_batch = model.predict(frames[i:i+batch_size], conf=0.6)
            detections.extend(detections_batch)
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        """
        gere les détections et le suivi des objets
        """
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path, "rb") as f:
                tracks = pickle.load(f)
            return tracks

        print("Détection des joueurs, gardiens et arbitres...")
        player_detections = self.detect_frames(frames, self.player_model)

        print("Détection du ballon...")
        ball_detections = self.detect_frames(frames, self.ball_model)

        tracks = {
            "players": [{} for _ in frames],
            "goalkeepers": [{} for _ in frames],
            "referees": [{} for _ in frames],
            "ball": [{} for _ in frames],
        }

        print("...")
        for frame_num, (player_detection, ball_detection) in enumerate(zip(player_detections, ball_detections)):
            cls_names = player_detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}

            player_supervision = sv.Detections.from_ultralytics(player_detection)
            ball_supervision = sv.Detections.from_ultralytics(ball_detection)

            detection_with_tracks = self.tracker.update_with_detections(player_supervision)

            for detection in detection_with_tracks:
                bbox = detection[0].tolist()
                class_id = detection[3]
                track_id = detection[4]

                if class_id == cls_names_inv["Player"]: 
                    tracks["players"][frame_num][track_id] = {"bbox": bbox}
                elif class_id == cls_names_inv["Goalkeeper"]:  
                    tracks["goalkeepers"][frame_num][track_id] = {"bbox": bbox}
                elif class_id == cls_names_inv["Referee"]:  
                    tracks["referees"][frame_num][track_id] = {"bbox": bbox}

            # ballon 
            for detection in ball_supervision:
                bbox = detection[0].tolist()
                track_id = 1  #ID fixe pour ballon
                tracks["ball"][frame_num][track_id] = {"bbox": bbox}

        if stub_path is not None:
            with open(stub_path, "wb") as f:
                pickle.dump(tracks, f)
                
                
        print("Réassignation des IDs pour une numérotation cohérente...")
        tracks["players"] = self.reassign_ids(tracks["players"])
        tracks["goalkeepers"] = self.reassign_ids(tracks["goalkeepers"])
        tracks["referees"] = self.reassign_ids(tracks["referees"])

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

            for track_id, player in tracks["players"][frame_num].items():
                color = (0, 191, 255)             
                frame = self.draw_ellipse(frame, player["bbox"], color, track_id)

            for track_id, goalkeeper in tracks["goalkeepers"][frame_num].items():
                color = (43, 247, 21) 
                frame = self.draw_ellipse(frame, goalkeeper["bbox"], color, track_id)

            for track_id, referee in tracks["referees"][frame_num].items():
                color = (255, 215, 0)  
                frame = self.draw_ellipse(frame, referee["bbox"], color, track_id)

            for track_id, ball in tracks["ball"][frame_num].items():
                color = (0, 255, 0) 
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

'''