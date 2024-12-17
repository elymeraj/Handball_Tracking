from utils import read_video, save_video
from trackers import Tracker

def main():
    player_model_path = "models/best.pt"
    ball_model_path = "models/best_ball_fin_53.pt"

    video_path = "input_videos/video2.mp4"
    video_frames = read_video(video_path)

    tracker = Tracker(player_model_path, ball_model_path)

    tracks = tracker.get_object_tracks(
        video_frames,
        read_from_stub=True,
        stub_path="stubs/tracks.pkl"
    )

    annotated_frames = tracker.draw_annotations(video_frames, tracks)

    output_path = "output_videos/output_video_kal.avi"
    save_video(annotated_frames, output_path)

    print("Vidéo sauvegardée dans :", output_path)

if __name__ == "__main__":
    main()



'''
import argparse
import os
import cv2
from utils import read_video, save_video
from trackers import Tracker
from ultralytics import YOLO


def main():
    player_model_path = "models/best.pt"
    ball_model_path = "models/best_ball_fin_53.pt"

    video_path = "input_videos/video2.mp4"
    video_frames = read_video(video_path)

    tracker = Tracker(player_model_path, ball_model_path)

    tracks = tracker.get_object_tracks(
        video_frames,
        read_from_stub=True,  
        stub_path="stubs/tracks.pkl"
    )

    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])

    annotated_frames = tracker.draw_annotations(video_frames, tracks)

    output_path = "output_videos/output_video.avi"
    save_video(annotated_frames, output_path)

    print("Video sauvegardee dans :", output_path)

if __name__ == "__main__":
    main()

'''