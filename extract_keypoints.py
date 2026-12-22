import os
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from gesture_data import extract_landmarks
from low_light import LowLightEnhancer, camera_size

mp_holistic = mp.solutions.holistic


def process_videos(input_dir, output_dir, low_light=True, det_conf=0.45,
                   track_conf=0.35, overwrite=False):
    """
    Scans input_dir for videos, extracts keypoint sequences, and saves them as .npy files.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Supported video formats
    video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    
    # Gather all video files recursively
    video_files = []
    for root, _, files in os.walk(input_path):
        for file in files:
            file_path = Path(root) / file
            if file_path.suffix.lower() in video_extensions:
                video_files.append(file_path)
                
    if not video_files:
        print(f"No video files found in {input_path}")
        return
        
    print(f"Found {len(video_files)} videos. Starting keypoint extraction...")
    enhancer = LowLightEnhancer() if low_light else None
    
    # Initialize MediaPipe model
    with mp_holistic.Holistic(
        min_detection_confidence=det_conf,
        min_tracking_confidence=track_conf,
    ) as holistic:
        for idx, video_path in enumerate(video_files, 1):
            # Maintain category subfolder structure
            relative_path = video_path.relative_to(input_path)
            category = relative_path.parent
            
            # Target output path (.npy file instead of .mp4)
            save_dir = output_path / category
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{video_path.stem}.npy"
            
            # Skip if already processed to save time
            if save_path.exists() and not overwrite:
                print(f"[{idx}/{len(video_files)}] Skipping (already exists): {save_path.name}")
                continue
                
            print(f"[{idx}/{len(video_files)}] Extracting: {relative_path}")
            
            if enhancer is not None:
                enhancer.reset()
            holistic.reset()  # Do not propagate tracking state between people/videos.
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                print(f"Warning: Could not open video {video_path.name}")
                continue
            sequence = []
            boosted_frames = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                if enhancer is not None:
                    frame, boosted, _ = enhancer.enhance(camera_size(frame))
                    if enhancer.too_dark:
                        sequence.append(np.zeros(258, np.float32))
                        continue
                    boosted_frames += int(boosted)
                    
                # MediaPipe requires RGB images
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                
                # Make detection
                results = holistic.process(image)
                
                # Extract landmarks
                landmarks = extract_landmarks(results)
                sequence.append(landmarks)
                
            cap.release()
            
            # Save the sequence as a numpy array
            if len(sequence) > 0:
                sequence_arr = np.array(sequence, dtype=np.float32) # Shape: (num_frames, 258)
                np.save(str(save_path), sequence_arr)
                suffix = f" (low-light boosted {boosted_frames}/{len(sequence)} frames)" if boosted_frames else ""
                print(f"Saved {save_path.name} with shape {sequence_arr.shape}{suffix}")
            else:
                print(f"Warning: No frames processed for {video_path.name}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract MediaPipe Holistic keypoints from videos.")
    parser.add_argument("--input_dir", type=str, default="./Dataset", help="Path to input videos dataset folder.")
    parser.add_argument("--output_dir", type=str, default="./Dataset_Keypoints", help="Path to output keypoints folder.")
    parser.add_argument("--det-conf", type=float, default=0.45, help="MediaPipe minimum detection confidence.")
    parser.add_argument("--track-conf", type=float, default=0.35, help="MediaPipe minimum tracking confidence.")
    parser.add_argument("--no-low-light", action="store_true", help="Disable adaptive low-light enhancement.")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract existing .npy files.")
    args = parser.parse_args()
    if not (0.0 < args.det_conf <= 1.0 and 0.0 < args.track_conf <= 1.0):
        parser.error("--det-conf and --track-conf must be in (0, 1].")
    
    process_videos(
        args.input_dir,
        args.output_dir,
        low_light=not args.no_low_light,
        det_conf=args.det_conf,
        track_conf=args.track_conf,
        overwrite=args.overwrite,
    )
