import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2 as cv
from enhance import NUCE_with_analysis, color_hist
import pyttsx3

# ====================== Voice Function ===========================
engine = pyttsx3.init()
engine.setProperty('rate', 175)
engine.setProperty('volume', 0.9)

def speak(text):
    """Convert text to speech."""
    engine.say(text)
    engine.runAndWait()

# ====================== Main App ===========================
class ImageEnhancerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("NUCE - Image Enhancement Tool")
        self.root.geometry("1000x700")
        self.root.configure(bg="#f0f0f0")

        self.original_img = None
        self.enhanced_img = None

        # Title
        tk.Label(root, text="NUCE - Image Enhancement Tool",
                 font=("Arial", 16), bg="#f0f0f0", fg="#333").pack(pady=20)

        # Buttons frame
        btn_frame = tk.Frame(root, bg="#f0f0f0")
        btn_frame.pack(pady=10)

        tk.Button(btn_frame, text="Upload Image", command=self.load_image,
                  bg="#4CAF50", fg="white", font=("Arial", 12), width=20).grid(row=0, column=0, padx=10)

        tk.Button(btn_frame, text="Show Histogram", command=self.show_histogram,
                  bg="#2196F3", fg="white", font=("Arial", 12), width=20).grid(row=0, column=1, padx=10)

        tk.Button(btn_frame, text="Save Enhanced Image", command=self.save_image,
                  bg="#FF9800", fg="white", font=("Arial", 12), width=20).grid(row=0, column=2, padx=10)

        # Status Label
        self.status = tk.Label(root, text="Status: Waiting for image...",
                               fg="#555", bg="#f0f0f0", font=("Arial", 12))
        self.status.pack(pady=10)

        # Image Display Area
        img_frame = tk.Frame(root, bg="#f0f0f0")
        img_frame.pack()

        self.canvas1 = tk.Label(img_frame, bg="white", width=400, height=400)
        self.canvas1.grid(row=0, column=0, padx=30)

        self.canvas2 = tk.Label(img_frame, bg="white", width=400, height=400)
        self.canvas2.grid(row=0, column=1, padx=30)

    # ====================== Functions ===========================

    def load_image(self):
        speak("Please select an image to upload.")
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if not path:
            speak("No image selected.")
            return
        self.status.config(text="Processing image... Please wait 3 seconds")
        speak("Image uploaded successfully. Enhancing image in three seconds.")
        self.root.after(3000, lambda: self.process_image(path))

    def process_image(self, path):
        speak("Enhancing image. Please wait.")
        self.original_img = cv.imread(path)
        resized = cv.resize(self.original_img, (400, 400))
        self.enhanced_img = NUCE_with_analysis(resized)
        self.show_image(resized, self.canvas1)
        self.show_image(self.enhanced_img, self.canvas2)
        self.status.config(text="✅ Status: Image enhanced successfully!")
        speak("Image enhancement completed successfully.")

    def show_image(self, img, canvas):
        img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img_rgb)
        img_tk = ImageTk.PhotoImage(img_pil)
        canvas.configure(image=img_tk)
        canvas.image = img_tk  # prevent garbage collection

    def show_histogram(self):
        if self.original_img is None:
            speak("Please upload an image first.")
            messagebox.showerror("Error", "Please upload an image first.")
            return
        color_hist(self.original_img)
        self.status.config(text="📊 Status: Histogram displayed.")
        speak("Histogram displayed successfully.")

    def save_image(self):
        if self.enhanced_img is None:
            speak("No enhanced image to save.")
            messagebox.showerror("Error", "No enhanced image to save.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".jpg",
                                            filetypes=[("JPEG", "*.jpg")])
        if path:
            cv.imwrite(path, self.enhanced_img)
            self.status.config(text="💾 Status: Image saved successfully.")
            speak("Enhanced image saved successfully.")

# ====================== Main Loop ===========================
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageEnhancerApp(root)
    speak("Welcome to the NUCE Image Enhancement Tool.")
    root.mainloop()
