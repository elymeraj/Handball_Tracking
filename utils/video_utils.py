import cv2

def read_video(video_path):
    """
    Lit une vidéo et retourne une liste de frames.
    
    Args:
        video_path (str): Chemin de la vidéo à lire.

    Returns:
        frames (list): Liste des frames extraites de la vidéo.
    """
    cap = cv2.VideoCapture(video_path)
    frames = []

    if not cap.isOpened():
        raise FileNotFoundError(f"probleme d'ouvrir la vidéo : {video_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)

    cap.release()
    print(f"Vidéo chargée : {video_path} ({len(frames)} frames)")
    return frames

def save_video(output_video_frames, output_video_path):
    """
    Sauvegarde une liste de frames dans un fichier vidéo.

    Args:
        output_video_frames (list): Liste des frames à sauvegarder.
        output_video_path (str): Chemin de la vidéo de sortie.

    Raises:
        ValueError: Si la liste des frames est vide.
    """
    if not output_video_frames:
        raise ValueError("La liste de frames est vide")

    height, width = output_video_frames[0].shape[:2]

    for i, frame in enumerate(output_video_frames):
        if frame.shape[:2] != (height, width):
            raise ValueError(f"Les dimensions des frames ne correspondent, erreur frame {i}.")

    fourcc = cv2.VideoWriter_fourcc(*'XVID')  # Codec vidéo
    out = cv2.VideoWriter(output_video_path, fourcc, 24, (width, height))

    for frame in output_video_frames:
        out.write(frame)

    out.release()
    print(f"Vidéo sauvegardée dans : {output_video_path}")
