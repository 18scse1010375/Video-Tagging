import os
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image

# Load pre-trained model
model = MobileNetV2(weights="imagenet")

class ImageTaggerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Image Tagging Tool")
        self.root.geometry("600x680")  # Slightly increased height for taller table
        self.root.configure(bg="#eef1f7")

        self.style = ttk.Style()
        self.style.configure("Treeview", font=("Segoe UI", 10), rowheight=26)
        self.style.configure("Treeview.Heading", font=("Segoe UI", 11, "bold"))

        title = tk.Label(root, text="AI Image Tagging Tool", font=("Segoe UI", 20, "bold"), bg="#eef1f7", fg="#2c3e50")
        title.pack(pady=(20, 5))

        # Frame for Image Preview
        self.preview_frame = tk.LabelFrame(root, text="Image Preview", font=("Segoe UI", 11, "bold"),
                                           bg="#ffffff", fg="#2c3e50", bd=2, relief="ridge", labelanchor='n')
        self.preview_frame.pack(padx=20, pady=10, fill="both", expand=False)

        self.img_label = tk.Label(self.preview_frame, bg="#ffffff")
        self.img_label.pack(padx=10, pady=10)

        # Button
        self.select_btn = tk.Button(
            root, text="Select Image", command=self.select_image,
            font=("Segoe UI", 12), bg="#2980b9", fg="white", padx=20, pady=6, relief="flat", activebackground="#3498db"
        )
        self.select_btn.pack(pady=10)

        # Prediction Table
        table_frame = tk.Frame(root, bg="#eef1f7")
        table_frame.pack(pady=10)

        self.tree = ttk.Treeview(table_frame, columns=("Label", "Confidence"), show="headings", height=15)  # Increased height
        self.tree.heading("Label", text="Label")
        self.tree.heading("Confidence", text="Confidence")

        self.tree.column("Label", width=420, anchor="w")         # Wider label column
        self.tree.column("Confidence", width=140, anchor="center")

        self.tree.pack(pady=5)

        # File Info
        self.file_label = tk.Label(root, text="", font=("Segoe UI", 10, "italic"), bg="#eef1f7", fg="#666")
        self.file_label.pack()

        # Footer
        footer = tk.Label(root, text="Powered by TensorFlow · MobileNetV2", font=("Segoe UI", 9),
                          bg="#eef1f7", fg="#aaa")
        footer.pack(side="bottom", pady=10)

    def select_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
        if not file_path:
            return

        # Show image (smaller size now)
        img = Image.open(file_path).convert("RGB")
        img = img.resize((200, 200))  # 👈 Reduced image size
        img_tk = ImageTk.PhotoImage(img)
        self.img_label.configure(image=img_tk)
        self.img_label.image = img_tk

        # Show file name
        self.file_label.config(text=f"File: {os.path.basename(file_path)}")

        # Predict
        img_array = image.img_to_array(img.resize((224, 224)))
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        preds = model.predict(img_array)
        decoded = decode_predictions(preds, top=15)[0]  # 👈 Showing top 15 predictions

        # Clear previous
        for i in self.tree.get_children():
            self.tree.delete(i)

        # Show predictions
        for tag in decoded:
            label = tag[1].replace("_", " ").title()
            confidence = f"{tag[2]*100:.2f}%"
            self.tree.insert("", "end", values=(label, confidence))


# Launch App
if __name__ == "__main__":
    root = tk.Tk()
    app = ImageTaggerApp(root)
    root.mainloop()
