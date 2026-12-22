import os
import cv2
import argparse
from pathlib import Path

def extract_frames(video_path, output_dir, frame_rate=1):
    """
    Extracts frames from a single video file.
    
    Args:
        video_path (Path): Path to the video file.
        output_dir (Path): Directory where frames will be saved.
        frame_rate (int): Extract every N-th frame (1 means every frame).
    """
    video_name = video_path.stem
    # Replace spaces and special characters in folder names to avoid potential issues
    safe_video_name = "".join([c if c.isalnum() or c in ('-', '_') else '_' for c in video_name])
    
    video_output_dir = output_dir / safe_video_name
    video_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Open the video file
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Processing: {video_path.name} ({total_frames} frames, {fps:.2f} FPS) -> {video_output_dir}")
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % frame_rate == 0:
            frame_filename = video_output_dir / f"frame_{saved_count:04d}.jpg"
            cv2.imwrite(str(frame_filename), frame)
            saved_count += 1
            
        frame_count += 1
        
    cap.release()
    print(f"Successfully extracted {saved_count} frames to {video_output_dir}")

def process_dataset(input_dir, output_dir, frame_rate=1, video_extensions=None):
    """
    Recursively finds all videos in the input directory and extracts their frames
    preserving the directory structure.
    """
    if video_extensions is None:
        video_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
        
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    if not input_path.exists():
        print(f"Error: Input directory '{input_dir}' does not exist.")
        return
        
    print(f"Scanning for videos in '{input_path.resolve()}'...")
    
    # Walk through the directory structure
    video_files = []
    for root, _, files in os.walk(input_path):
        for file in files:
            file_path = Path(root) / file
            if file_path.suffix.lower() in video_extensions:
                video_files.append(file_path)
                
    if not video_files:
        print("No video files found.")
        return
        
    print(f"Found {len(video_files)} video files. Starting frame extraction...")
    
    for i, video_path in enumerate(video_files, 1):
        # Calculate relative path to preserve subfolder hierarchy
        relative_path = video_path.relative_to(input_path)
        
        # Output directory structure mirrors input structure
        video_output_parent = output_path / relative_path.parent
        
        print(f"\n[{i}/{len(video_files)}]:")
        extract_frames(video_path, video_output_parent, frame_rate)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract frames from videos in a dataset directory.")
    parser.add_argument("--input_dir", type=str, default="./Dataset", help="Directory containing the input video folders.")
    parser.add_argument("--output_dir", type=str, default="./Dataset_Frames", help="Directory where extracted frames will be saved.")
    parser.add_argument("--frame_rate", type=int, default=1, help="Extract every N-th frame (default: 1, i.e., all frames).")
    
    args = parser.parse_args()
    
    process_dataset(args.input_dir, args.output_dir, args.frame_rate)
