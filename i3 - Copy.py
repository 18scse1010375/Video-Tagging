import os
import csv
import tkinter as tk
from tkinter import filedialog, ttk
from tkinterdnd2 import DND_FILES, TkinterDnD
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image

# Load default model
model = MobileNetV2(weights="imagenet")


class ImageTaggerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Image Tagging Tool")
        self.root.geometry("620x720")

        self.is_dark = True  # Start in dark mode

        self.setup_styles()
        self.build_ui()
        self.apply_theme()

    def setup_styles(self):
        self.style = ttk.Style()
        self.style.theme_use("clam")

    def build_ui(self):
        # Theme Toggle Button
        self.theme_btn = tk.Button(self.root, text="🌙 Toggle Theme", command=self.toggle_theme,
                                   font=("Segoe UI", 10), padx=10, pady=4)
        self.theme_btn.pack(anchor="ne", pady=5, padx=10)

        # Title
        self.title_label = tk.Label(self.root, text="AI Image Tagging Tool", font=("Segoe UI", 20, "bold"))
        self.title_label.pack(pady=(10, 5))

        # Image Preview
        self.preview_frame = tk.LabelFrame(self.root, text="Image Preview", font=("Segoe UI", 11, "bold"))
        self.preview_frame.pack(padx=20, pady=10, fill="both", expand=False)

        self.img_label = tk.Label(self.preview_frame)
        self.img_label.pack(padx=10, pady=10)

        # File Select Button
        self.select_btn = tk.Button(self.root, text="Select Image", command=self.select_image,
                                    font=("Segoe UI", 12), padx=20, pady=6)
        self.select_btn.pack(pady=10)

        # Export Button
        self.export_btn = tk.Button(self.root, text="Export Predictions", command=self.export_predictions,
                                    font=("Segoe UI", 11), padx=15, pady=5)
        self.export_btn.pack(pady=5)

        # Prediction Table
        table_frame = tk.Frame(self.root)
        table_frame.pack(pady=10)

        self.tree = ttk.Treeview(table_frame, columns=("Label", "Confidence"), show="headings", height=15)
        self.tree.heading("Label", text="Label")
        self.tree.heading("Confidence", text="Confidence")
        self.tree.column("Label", width=420, anchor="w")
        self.tree.column("Confidence", width=140, anchor="center")
        self.tree.pack()

        self.file_label = tk.Label(self.root, text="", font=("Segoe UI", 10, "italic"))
        self.file_label.pack()

        self.footer = tk.Label(self.root, text="Powered by TensorFlow · MobileNetV2",
                               font=("Segoe UI", 9))
        self.footer.pack(side="bottom", pady=10)

        # Drag & Drop support
        self.root.drop_target_register(DND_FILES)
        self.root.dnd_bind('<<Drop>>', self.handle_drop)

    def toggle_theme(self):
        self.is_dark = not self.is_dark
        self.apply_theme()

    def apply_theme(self):
        if self.is_dark:
            bg = "#1e1e1e"
            fg = "#ffffff"
            frame_bg = "#2e2e2e"
            table_style = {
                "background": "#2b2b2b",
                "foreground": "white",
                "fieldbackground": "#2b2b2b"
            }
            btn_bg = "#2980b9"
            self.theme_btn.config(text="☀️ Light Mode")
        else:
            bg = "#f7f7f7"
            fg = "#000000"
            frame_bg = "#ffffff"
            table_style = {
                "background": "#ffffff",
                "foreground": "#000000",
                "fieldbackground": "#ffffff"
            }
            btn_bg = "#0078d7"
            self.theme_btn.config(text="🌙 Dark Mode")

        # Set background/foreground
        self.root.configure(bg=bg)
        self.title_label.configure(bg=bg, fg=fg)
        self.preview_frame.configure(bg=frame_bg, fg=fg)
        self.img_label.configure(bg=frame_bg)
        self.file_label.configure(bg=bg, fg=fg)
        self.footer.configure(bg=bg, fg=fg)

        self.select_btn.configure(bg=btn_bg, fg="white", activebackground=btn_bg)
        self.export_btn.configure(bg="#27ae60", fg="white", activebackground="#2ecc71")
        self.theme_btn.configure(bg="#444" if self.is_dark else "#ddd", fg="white" if self.is_dark else "black")

        # Apply Treeview style
        self.style.configure("Treeview", **table_style, font=("Segoe UI", 10), rowheight=26)
        self.style.configure("Treeview.Heading", font=("Segoe UI", 11, "bold"))

    def select_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
        if file_path:
            self.load_image_and_predict(file_path)

    def handle_drop(self, event):
        file_path = event.data.strip('{}')
        if os.path.isfile(file_path):
            self.load_image_and_predict(file_path)

    def load_image_and_predict(self, file_path):
        # Show image
        img = Image.open(file_path).convert("RGB")
        img = img.resize((200, 200))
        img_tk = ImageTk.PhotoImage(img)
        self.img_label.configure(image=img_tk)
        self.img_label.image = img_tk

        self.file_label.config(text=f"File: {os.path.basename(file_path)}")

        # Preprocess
        img_array = image.img_to_array(img.resize((224, 224)))
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        preds = model.predict(img_array)

        for row in self.tree.get_children():
            self.tree.delete(row)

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


# Launch the app
if __name__ == "__main__":
    root = TkinterDnD.Tk()
    app = ImageTaggerApp(root)
    root.mainloop()
