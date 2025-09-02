import os
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image

# Load the pre-trained model
model = MobileNetV2(weights="imagenet")

class ImageTaggerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Image Tagger")
        self.root.geometry("720x620")
        self.root.configure(bg="#f7f9fb")

        # Title
        title = tk.Label(root, text="AI Image Tagging Tool", font=("Segoe UI", 18, "bold"), bg="#f7f9fb", fg="#333")
        title.pack(pady=15)

        # Frame for image preview
        self.preview_frame = tk.Frame(root, bg="#ffffff", bd=2, relief="solid")
        self.preview_frame.pack(pady=10)
        self.img_label = tk.Label(self.preview_frame, bg="#ffffff")
        self.img_label.pack()

        # Button
        self.select_btn = tk.Button(
            root, text="Select Image", command=self.select_image,
            font=("Segoe UI", 12), bg="#0078d7", fg="white", padx=20, pady=5
        )
        self.select_btn.pack(pady=15)

        # Results Box
        self.result_label = tk.Label(root, text="Predictions:", font=("Segoe UI", 14, "bold"), bg="#f7f9fb", fg="#555")
        self.result_label.pack()

        self.result_box = tk.Text(root, height=7, width=70, font=("Consolas", 11), bg="#f0f0f0", bd=1, relief="solid")
        self.result_box.pack(pady=5)

        # Footer
        footer = tk.Label(root, text="Powered by TensorFlow · MobileNetV2", font=("Segoe UI", 9), bg="#f7f9fb", fg="#999")
        footer.pack(side="bottom", pady=8)

    def select_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
        if not file_path:
            return

        # Load and display image
        img = Image.open(file_path).convert("RGB")
        img = img.resize((300, 300))
        img_tk = ImageTk.PhotoImage(img)
        self.img_label.configure(image=img_tk)
        self.img_label.image = img_tk

        # Preprocess and predict
        img_array = image.img_to_array(img.resize((224, 224)))
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        preds = model.predict(img_array)
        decoded = decode_predictions(preds, top=5)[0]

        # Show predictions
        self.result_box.delete("1.0", tk.END)
        self.result_box.insert(tk.END, f"File: {os.path.basename(file_path)}\n\n")
        for tag in decoded:
            label = tag[1].replace("_", " ").title()
            confidence = f"{tag[2]*100:.2f}%"
            self.result_box.insert(tk.END, f"- {label:<20} {confidence}\n")

# Launch GUI
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageTaggerApp(root)
    root.mainloop()
