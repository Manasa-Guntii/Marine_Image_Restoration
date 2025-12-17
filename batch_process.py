import os
import cv2 as cv
from enhancer import NUCE_with_analysis

dir_path = "./images/"
result_dir = "./results/"

os.makedirs(result_dir, exist_ok=True)

img_w, img_h = 350, 350

for filename in os.listdir(dir_path):
    img_path = os.path.join(dir_path, filename)
    img = cv.imread(img_path)
    if img is None:
        print(f"Skipping non-image file: {filename}")
        continue
    img = cv.resize(img, (img_w, img_h))
    enhanced = NUCE_with_analysis(img)
    output_path = os.path.join(result_dir, filename)
    cv.imwrite(output_path, enhanced)
    print(f"Processed and saved: {filename}")

print("Batch processing complete!")

