import os
import cv2 as cv
from enhance import *

video_path = './input_video.mp4'
output_path = './results/enhanced_video_hd.avi'

os.makedirs('./results', exist_ok=True)

cap = cv.VideoCapture(video_path)
if not cap.isOpened():
    print(f"Cannot open {video_path}")
    exit()

frame_width = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv.CAP_PROP_FPS)

fourcc = cv.VideoWriter_fourcc(*'MJPG')  # Better quality codec
out = cv.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Process original size frame
    enhanced_frame = NUCE_with_analysis(frame)

    out.write(enhanced_frame)
    frame_count += 1

print(f"Processed {frame_count} frames, saved to {output_path}")

cap.release()
out.release()
