import streamlit as st
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tempfile
import os
import concurrent.futures
import time

# ==========================
# NUCE Advanced Enhancement Functions
# ==========================
def color_hist(img):
    """Display color histogram for each channel."""
    fig, ax = plt.subplots(3, 1, figsize=(6, 8))
    ax[0].hist(img[:, :, 0].flatten(), color='blue', bins=256)
    ax[0].set_title('Blue Channel')
    ax[1].hist(img[:, :, 1].flatten(), color='green', bins=256)
    ax[1].set_title('Green Channel')
    ax[2].hist(img[:, :, 2].flatten(), color='red', bins=256)
    ax[2].set_title('Red Channel')
    plt.tight_layout()
    st.pyplot(fig)

def image(input):
    """Reconstruct image from B, G, R channels."""
    for p in input:
        if p[1] == "B":
            b = p[0]
        elif p[1] == "G":
            g = p[0]
        elif p[1] == "R":
            r = p[0]
    img = np.dstack([b, g, r])
    return np.array(img, dtype=np.uint8)

def superior_inferior_split(img):
    """Find channels with max, intermediate, and min mean intensity."""
    B, G, R = cv2.split(img)
    means = {"B": np.mean(B), "G": np.mean(G), "R": np.mean(R)}
    ordered = sorted(means.items(), key=lambda x: x[1], reverse=True)
    labels = ["Pmax", "Pint", "Pmin"]
    result = {}
    for label, (ch, _) in zip(labels, ordered):
        result[label] = [locals()[ch], ch]
    return result

def neutralize_image(img):
    """Perform color channel neutralization."""
    track = superior_inferior_split(img)
    Pmax = track["Pmax"][0]
    Pint = track["Pint"][0]
    Pmin = track["Pmin"][0]
    J = (np.sum(Pmax) - np.sum(Pint)) / (np.sum(Pmax) + np.sum(Pint))
    K = (np.sum(Pmax) - np.sum(Pmin)) / (np.sum(Pmax) + np.sum(Pmin))
    track["Pint"][0] = Pint + (J * Pmax)
    track["Pmin"][0] = Pmin + (K * Pmax)
    return image(track.values())

def Stretching(image):
    """Apply contrast stretching."""
    LSR_img = []
    USR_img = []
    height, width = image.shape[:2]

    for i in range(image.shape[2]):
        img_hist = image[:, :, i]
        max_P = np.max(img_hist)
        min_P = np.min(img_hist)
        mean_P = np.mean(img_hist)
        median_P = np.median(img_hist)
        avg_point = (mean_P + median_P) / 2

        LS_img = np.zeros((height, width))
        US_img = np.zeros((height, width))

        for x in range(height):
            for y in range(width):
                val = img_hist[x][y]
                if val < avg_point:
                    LS_img[x][y] = int(((val - min_P) * ((255 - min_P) / (avg_point - min_P)) + min_P))
                    US_img[x][y] = 0
                else:
                    LS_img[x][y] = 255
                    US_img[x][y] = int(((val - avg_point) * (255 / (max_P - avg_point))))

        LSR_img.append(LS_img)
        USR_img.append(US_img)

    LS = np.array(np.dstack(LSR_img), dtype=np.uint8)
    US = np.array(np.dstack(USR_img), dtype=np.uint8)
    return LS, US

def enhanced_image(img1, img2):
    """Combine two images for enhancement."""
    return cv2.addWeighted(img1, 0.5, img2, 0.5, 0)

def NUCE_with_analysis(img, show_hist=False):
    """Perform NUCE-based image enhancement with optional histogram display."""
    if show_hist:
        color_hist(img)
    neutralized = neutralize_image(img)
    lower_stretch, upper_stretch = Stretching(neutralized)
    enhanced = enhanced_image(lower_stretch, upper_stretch)
    return enhanced

# ==========================
# Streamlit App
# ==========================
st.set_page_config(page_title="NUCE Underwater Enhancer", layout="wide")
st.title("🌊 NUCE Underwater Image & Video Enhancer")

st.sidebar.header("User Input Parameters:")
max_images = st.sidebar.number_input("Max images to process/display", min_value=1, max_value=50, value=5)
frame_stride = st.sidebar.number_input("Video frame processing stride (process 1 frame every N)", min_value=1, max_value=10, value=2)

st.write("---")
upload_type = st.radio("Select input type:", ("Image", "Video"))

# ==========================
# IMAGE ENHANCEMENT
# ==========================
if upload_type == "Image":
    uploaded_files = st.file_uploader("Upload images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    if uploaded_files:
        for idx, file in enumerate(uploaded_files[:max_images]):
            file_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img is not None:
                enhanced_img = NUCE_with_analysis(img, show_hist=False)

                st.subheader(f"Image {idx + 1}")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original Image", use_container_width=True)
                with col2:
                    st.image(cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2RGB), caption="Enhanced Image", use_container_width=True)
                with col3:
                    color_hist(enhanced_img)

# ==========================
# VIDEO ENHANCEMENT
# ==========================
if upload_type == "Video":
    uploaded_video = st.file_uploader("Upload video", type=["mp4", "avi", "mov"])
    if uploaded_video is not None:
        temp_input = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_video.name)[-1])
        temp_input.write(uploaded_video.read())
        temp_input.flush()
        temp_input.close()
        video_path = temp_input.name

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            st.error("Unable to open video file.")
            st.stop()

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps

        if duration > 300:
            st.warning("⚠️ Video exceeds 5 minutes. Please upload a shorter video.")
            cap.release()
            os.remove(video_path)
            st.stop()

        st.info(f"🎥 Loaded video: {duration:.1f}s | {frame_width}x{frame_height} | {fps:.1f} FPS")

        frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()

        total_frames = len(frames)
        if total_frames == 0:
            st.error("No frames found in the uploaded video.")
            os.remove(video_path)
            st.stop()

        estimated = (total_frames / fps) * (frame_stride / 3)
        st.write(f"⏳ Estimated enhancement time: ~{estimated:.1f} seconds")

        start_time = time.time()
        progress = st.progress(0)
        enhanced_frames = [None] * total_frames

        def process_frame(i):
            try:
                return (i, NUCE_with_analysis(frames[i], show_hist=False))
            except Exception:
                return (i, frames[i])

        st.write("🚀 Enhancing video frames...")
        indices_to_process = [i for i in range(0, total_frames, frame_stride)]

        with concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
            for idx, result in enumerate(executor.map(process_frame, indices_to_process)):
                i, enhanced = result
                enhanced_frames[i] = enhanced
                progress.progress(int((idx / len(indices_to_process)) * 100))

        # Fill skipped frames
        for i in range(1, total_frames):
            if enhanced_frames[i] is None:
                enhanced_frames[i] = enhanced_frames[i - 1]
        progress.progress(100)

        total_time = time.time() - start_time
        st.success(f"✅ Enhancement done in {total_time:.2f} seconds!")

        # Save video
        temp_output = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        output_path = temp_output.name
        temp_output.close()

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        for f in enhanced_frames:
            out.write(f)
        out.release()

        if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
            st.error("❌ Failed to save output video.")
        else:
            st.success("🎬 Video enhancement complete! Now playing:")
            with open(output_path, "rb") as video_file:
                st.video(video_file.read())

            st.download_button(
                label="⬇️ Download Enhanced Video",
                data=open(output_path, "rb").read(),
                file_name="enhanced_video.mp4",
                mime="video/mp4"
            )

        os.remove(video_path)
