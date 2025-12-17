import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt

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
    plt.show(block=False)  # Non-blocking display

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
    B, G, R = cv.split(img)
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
    return cv.addWeighted(img1, 0.5, img2, 0.5, 0)

def NUCE_with_analysis(img, show_hist=False):
    """Perform NUCE-based image enhancement with optional histogram display."""
    if show_hist:
        color_hist(img)
    neutralized = neutralize_image(img)
    lower_stretch, upper_stretch = Stretching(neutralized)
    enhanced = enhanced_image(lower_stretch, upper_stretch)
    return enhanced
