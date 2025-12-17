import cv2 as cv
import numpy as np
from enhance import NUCE_with_analysis
import sys
import os

def video_enhance(video_path):
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Error: Cannot open video.")
        return

    total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    print(f"Processing video: {video_path}")
    print(f"Total frames: {total_frames}")

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        frame = cv.resize(frame, (400, 400))

        try:
            enhanced = NUCE_with_analysis(frame, show_hist=False)
        except Exception as e:
            print(f"⚠️ Error enhancing frame {frame_count}: {e}")
            enhanced = frame

        stacked = np.hstack((frame, enhanced))

        cv.imshow("Original | Enhanced", stacked)
        key = cv.waitKey(1)
        if key == 27:  # ESC
            break

        if frame_count % 10 == 0:
            print(f"Processed {frame_count}/{total_frames} frames")

    cap.release()
    cv.destroyAllWindows()

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 video_enhance.py path_to_video")
        return

    video_path = sys.argv[1]
    if not os.path.exists(video_path):
        print("❌ Video file does not exist.")
        return

    video_enhance(video_path)

if __name__ == "__main__":
    main()
