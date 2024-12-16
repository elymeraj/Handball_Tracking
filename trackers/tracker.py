from ultralytics import YOLO
import supervision as sv
import numpy as np
import pickle
import os
from utils import get_center_of_bbox, get_bbox_width
import cv2
import pandas as pd

# test
'''
class Tracker:
    
    def __init__(self, player_model_path, ball_model_path):
        """
        Initialise les modèles YOLO pour les joueurs, gardiens, arbitres et ballon.
        """
        print("Chargement des modèles YOLO...")
        self.player_model = YOLO(player_model_path)  
        self.ball_model = YOLO(ball_model_path)  
        self.tracker = sv.ByteTrack()  # Initialise le tracker
        print("Modèles chargés avec succès.")
    
    def interpolate_ball_positions(self, ball_positions):
        """
        Interpole les positions manquantes du ballon pour une trajectoire fluide.
        
        Args:
            ball_positions (list): Liste des positions du ballon pour chaque frame.
        
        Returns:
            list: Liste mise à jour des positions du ballon avec les valeurs interpolées.
        """
        # Extraire les positionspour chaque frame
        ball_positions = [x.get(1, {}).get('bbox', []) for x in ball_positions]

        # Créer un DataFrame pourl'interpolation
        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])

        # Interpoler les valeurs manquantes
        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()  # Remplir les valeurs initiales manquantes

        # Reconvertir les données interpolées en liste de dictionnaires
        ball_positions = [{1: {"bbox": x}} for x in df_ball_positions.to_numpy().tolist()]

        return ball_positions
    
    def detect_frames(self, frames, model, batch_size=20):
        """
        Divise les frames en lots et détecte les objets dans chaque lot.
        """
        detections = []
        for i in range(0, len(frames), batch_size):
            print(f"Traitement batch {i // batch_size + 1}")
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

        print("Combinaison des détections pour suivi...")
        for frame_num, (player_detection, ball_detection) in enumerate(zip(player_detections, ball_detections)):
            cls_names = player_detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}

            # Convertir les détections en format Supervision
            player_supervision = sv.Detections.from_ultralytics(player_detection)
            ball_supervision = sv.Detections.from_ultralytics(ball_detection)

            # Suivi des objets detectes 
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
                elif class_id == cls_names_inv["Referee"]:  
                    tracks["referees"][frame_num][track_id] = {"bbox": bbox}

            # ballon 
            for detection in ball_supervision:
                bbox = detection[0].tolist()
                track_id = 1  # Ball est unique, donc ID fixe
                tracks["ball"][frame_num][track_id] = {"bbox": bbox}

        # Sauvegarder les pistes si un fichier de stub est spécifié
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

'''



from ultralytics import YOLO
import supervision as sv
import numpy as np
import pickle
import os
from utils import get_center_of_bbox, get_bbox_width
import cv2
import pandas as pd
from filterpy.kalman import KalmanFilter
from scipy.optimize import curve_fit


class Tracker:
    
    def __init__(self, player_model_path, ball_model_path):
        """
        Initialise les modèles YOLO pour les joueurs, gardiens, arbitres et ballon.
        """
        print("Chargement des modèles YOLO...")
        self.player_model = YOLO(player_model_path)  
        self.ball_model = YOLO(ball_model_path)  
        self.tracker = sv.ByteTrack()  # Initialise le tracker
        self.kf = None  # Filtre de Kalman pour le ballon
        print("Modèles chargés avec succès.")
    
    def initialize_kalman_filter(self):
        """
        Initialise le filtre de Kalman pour le ballon.
        """
        self.kf = KalmanFilter(dim_x=4, dim_z=2)  # 4 états : [x, y, vx, vy], 2 mesures : [x, y]
        self.kf.F = np.array([[1, 0, 1, 0],  # Matrice de transition d'état
                            [0, 1, 0, 1],
                            [0, 0, 1, 0],
                            [0, 0, 0, 1]])
        self.kf.H = np.array([[1, 0, 0, 0],  # Matrice d'observation
                            [0, 1, 0, 0]])
        self.kf.P *= 1000  # Incertitude initiale élevée
        self.kf.R = np.array([[10, 0],       # Bruit de mesure
                            [0, 10]])
        self.kf.Q = np.eye(4) * 0.01         # Bruit de processus (petit pour lisser)

    def predict_ball_position(self):
        """
        Prédit la position future du ballon à l'aide du filtre de Kalman.
        """
        self.kf.predict()
        return self.kf.x[:2]  # Retourne [x, y] prédit

    def update_ball_position(self, measured_position):
        """
        Met à jour le filtre de Kalman avec une position mesurée.
        """
        self.kf.update(measured_position)

    def fit_parabolic_trajectory(self, positions):
        """
        Ajuste une courbe parabolique aux dernières positions connues du ballon.
        """
        def parabola(x, a, b, c):
            return a * x**2 + b * x + c

        if len(positions) < 3:  # Besoin d'au moins 3 points pour ajuster une parabole
            return None

        x_vals = [p[0] for p in positions]
        y_vals = [p[1] for p in positions]

        try:
            params, _ = curve_fit(parabola, x_vals, y_vals)
            return params
        except Exception as e:
            print(f"Erreur d'ajustement de parabole : {e}")
            return None

    def predict_parabolic_position(self, x, params):
        """
        Prédit la position y pour une valeur x donnée à partir des paramètres de la parabole.
        """
        if params is None:
            return None
        a, b, c = params
        return a * x**2 + b * x + c

    def interpolate_ball_positions(self, ball_positions):
        """
        Interpole les positions manquantes du ballon pour une trajectoire fluide.
        """
        ball_positions = [x.get(1, {}).get('bbox', []) for x in ball_positions]

        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])

        # Interpoler les valeurs manquantes
        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()  # Remplir les valeurs initiales manquantes

        ball_positions = [{1: {"bbox": x}} for x in df_ball_positions.to_numpy().tolist()]

        return ball_positions

    def detect_frames(self, frames, model, batch_size=20):
        """
        Divise les frames en lots et détecte les objets dans chaque lot.
        """
        detections = []
        for i in range(0, len(frames), batch_size):
            print(f"Traitement batch {i // batch_size + 1}")
            detections_batch = model.predict(frames[i:i+batch_size], conf=0.6)
            detections.extend(detections_batch)
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        """
        Gère les détections et le suivi des objets, avec Kalman et ajustement de trajectoire pour le ballon.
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

        # Initialise le Kalman Filter pour le ballon
        self.initialize_kalman_filter()

        print("Combinaison des détections pour suivi...")
        ball_positions = []  # Historique des positions pour ajustement parabolique
        for frame_num, (player_detection, ball_detection) in enumerate(zip(player_detections, ball_detections)):
            cls_names = player_detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}

            # Convertir les détections en format Supervision
            player_supervision = sv.Detections.from_ultralytics(player_detection)
            ball_supervision = sv.Detections.from_ultralytics(ball_detection)

            # Suivi des joueurs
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

            # Gestion du ballon
            if ball_supervision:
                for detection in ball_supervision:
                    bbox = detection[0].tolist()
                    track_id = 1
                    tracks["ball"][frame_num][track_id] = {"bbox": bbox}

                    # Mise à jour du filtre de Kalman avec position mesurée
                    ball_center = get_center_of_bbox(bbox)
                    self.update_ball_position(ball_center)
                    ball_positions.append(ball_center)
            else:
                # Prédiction via Kalman si le ballon n'est pas détecté
                predicted_position = self.predict_ball_position()
                bbox = [predicted_position[0], predicted_position[1]] * 2  # Dummy bbox
                tracks["ball"][frame_num][1] = {"bbox": bbox}

                # Ajustement parabolique pour longues occultations
                if len(ball_positions) > 5:  # Utilise les dernières positions
                    params = self.fit_parabolic_trajectory(ball_positions[-5:])
                    if params is not None:
                        predicted_y = self.predict_parabolic_position(predicted_position[0], params)
                        if predicted_y is not None:
                            bbox = [predicted_position[0], predicted_y] * 2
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
