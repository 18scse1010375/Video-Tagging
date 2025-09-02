import os
import csv
import tkinter as tk
from tkinter import filedialog, ttk
from tkinterdnd2 import DND_FILES, TkinterDnD
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
# from tensorflow.keras.models import load_model  # For custom model

# --- Model Setup ---
USE_CUSTOM_MODEL = False  # Set to True if using your own model
if USE_CUSTOM_MODEL:
    # model = load_model("your_model_path.h5")
    # class_labels = ["cat", "dog", "car", "tree", ...]  # your labels
    raise NotImplementedError("Custom model logic is not filled yet.")
else:
    model = MobileNetV2(weights="imagenet")

class ImageTaggerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Image Tagging Tool")
        self.root.geometry("620x720")
        self.root.configure(bg="#1e1e1e")

        self.style = ttk.Style()
        self.style.theme_use("clam")
        self.style.configure("Dark.Treeview",
                             background="#2b2b2b",
                             foreground="white",
                             fieldbackground="#2b2b2b",
                             rowheight=26,
                             font=("Segoe UI", 10))
        self.style.configure("Treeview.Heading", font=("Segoe UI", 11, "bold"))

        title = tk.Label(root, text="AI Image Tagging Tool", font=("Segoe UI", 20, "bold"),
                         bg="#1e1e1e", fg="white")
        title.pack(pady=(20, 5))

        # Image Preview Frame
        self.preview_frame = tk.LabelFrame(root, text="Image Preview", font=("Segoe UI", 11, "bold"),
                                           bg="#2e2e2e", fg="white", bd=2, relief="ridge", labelanchor='n')
        self.preview_frame.pack(padx=20, pady=10, fill="both", expand=False)

        self.img_label = tk.Label(self.preview_frame, bg="#2e2e2e")
        self.img_label.pack(padx=10, pady=10)

        # Select Button
        self.select_btn = tk.Button(
            root, text="Select Image", command=self.select_image,
            font=("Segoe UI", 12), bg="#2980b9", fg="white", padx=20, pady=6, relief="flat", activebackground="#3498db"
        )
        self.select_btn.pack(pady=10)

        # Export Button
        self.export_btn = tk.Button(
            root, text="Export Predictions", command=self.export_predictions,
            font=("Segoe UI", 11), bg="#27ae60", fg="white", padx=15, pady=5
        )
        self.export_btn.pack(pady=5)

        # Prediction Table
        table_frame = tk.Frame(root, bg="#1e1e1e")
        table_frame.pack(pady=10)

        self.tree = ttk.Treeview(table_frame, columns=("Label", "Confidence"),
                                 show="headings", height=15, style="Dark.Treeview")
        self.tree.heading("Label", text="Label")
        self.tree.heading("Confidence", text="Confidence")

        self.tree.column("Label", width=420, anchor="w")
        self.tree.column("Confidence", width=140, anchor="center")
        self.tree.pack(pady=5)

        self.file_label = tk.Label(root, text="", font=("Segoe UI", 10, "italic"),
                                   bg="#1e1e1e", fg="#aaaaaa")
        self.file_label.pack()

        footer = tk.Label(root, text="Powered by TensorFlow · MobileNetV2",
                          font=("Segoe UI", 9), bg="#1e1e1e", fg="#666")
        footer.pack(side="bottom", pady=10)

        # Drag and Drop Support
        self.root.drop_target_register(DND_FILES)
        self.root.dnd_bind('<<Drop>>', self.handle_drop)

    def select_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
        if file_path:
            self.load_image_and_predict(file_path)

    def handle_drop(self, event):
        file_path = event.data.strip('{}')
        if os.path.isfile(file_path):
            self.load_image_and_predict(file_path)

    def load_image_and_predict(self, file_path):
        # Show preview
        img = Image.open(file_path).convert("RGB")
        img = img.resize((200, 200))
        img_tk = ImageTk.PhotoImage(img)
        self.img_label.configure(image=img_tk)
        self.img_label.image = img_tk

        self.file_label.config(text=f"File: {os.path.basename(file_path)}")

        # Preprocess image
        img_array = image.img_to_array(img.resize((224, 224)))
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        preds = model.predict(img_array)

        # Clear old predictions
        for row in self.tree.get_children():
            self.tree.delete(row)

        if USE_CUSTOM_MODEL:
            preds = preds[0]
            top_indices = preds.argsort()[-15:][::-1]
            for i in top_indices:
                label = class_labels[i]
                confidence = f"{preds[i]*100:.2f}%"
                self.tree.insert("", "end", values=(label, confidence))
        else:
            decoded = decode_predictions(preds, top=15)[0]
            for tag in decoded:
                label = tag[1].replace("_", " ").title()
                confidence = f"{tag[2]*100:.2f}%"
                self.tree.insert("", "end", values=(label, confidence))

    def export_predictions(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".csv",
                                                 filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        with open(file_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Label", "Confidence"])
            for row in self.tree.get_children():
                writer.writerow(self.tree.item(row)["values"])


# --- Run App ---
if __name__ == "__main__":
    root = TkinterDnD.Tk()
    app = ImageTaggerApp(root)
    root.mainloop()
