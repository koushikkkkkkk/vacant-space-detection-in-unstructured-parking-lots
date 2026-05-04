import cv2
import os
import sys

def process_video(input_path, output_path, target_duration=30.0):
    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found.")
        sys.exit(1)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Cannot open {input_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # We want exactly `target_duration` seconds
    target_frames = int(target_duration * fps)

    # Read all frames into memory (or just read repeatedly from disk if it's too big, 
    # but let's read them into a list if it's not huge, otherwise we just reset the capture)
    # Since 4k might be large, we'll reset capture instead of storing in memory.
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frames_written = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    print(f"Generating a {target_duration}s video at {fps} FPS, {width}x{height} resolution...")
    
    while frames_written < target_frames:
        ret, frame = cap.read()
        if not ret:
            # End of video reached before target duration, loop back
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame even after rewinding.")
                break
                
        out.write(frame)
        frames_written += 1
        
        if frames_written % int(fps * 5) == 0:
            print(f"Processed {frames_written}/{target_frames} frames...")

    cap.release()
    out.release()
    print(f"Successfully generated {output_path} with exactly {target_duration} seconds.")

if __name__ == '__main__':
    process_video("raw_unannotated_parking.mp4", "raw_drone_parking_30s.mp4", 30.0)
