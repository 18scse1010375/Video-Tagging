import os
import csv
import tkinter as tk
from tkinter import filedialog, ttk
from tkinterdnd2 import DND_FILES, TkinterDnD
from PIL import Image, ImageTk
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image

# Load pre-trained model
model = MobileNetV2(weights="imagenet")

class ImageTaggerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Image Tagging Tool (Batch Enabled)")
        self.root.geometry("900x750")
        self.is_dark = True
        self.current_images = []

        self.setup_styles()
        self.build_ui()
        self.apply_theme()

    def setup_styles(self):
        self.style = ttk.Style()
        self.style.theme_use("clam")

    def build_ui(self):
        self.theme_btn = tk.Button(self.root, text="🌙 Toggle Theme", command=self.toggle_theme,
                                   font=("Segoe UI", 10), padx=10, pady=4)
        self.theme_btn.pack(anchor="ne", pady=5, padx=10)

        self.title_label = tk.Label(self.root, text="AI Image Tagging Tool (Batch Enabled)",
                                    font=("Segoe UI", 20, "bold"))
        self.title_label.pack(pady=(10, 5))

        # Multi-image preview scrollable frame
        self.preview_frame = tk.LabelFrame(self.root, text="Image Previews", font=("Segoe UI", 11, "bold"), width=600, height=250)
        self.preview_frame.pack(padx=20, pady=10)
        self.preview_frame.pack_propagate(False)

        canvas = tk.Canvas(self.preview_frame, height=250, width=580, borderwidth=0)
        self.scroll_frame = tk.Frame(canvas)
        self.scrollbar = tk.Scrollbar(self.preview_frame, orient="horizontal", command=canvas.xview)
        canvas.configure(xscrollcommand=self.scrollbar.set)

        self.scrollbar.pack(side="bottom", fill="x")
        canvas.pack(side="top", fill="both", expand=True)
        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        self.scroll_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        self.image_thumbnails = []  # To hold references

        # Row for Select and Export buttons
        button_row = tk.Frame(self.root)
        button_row.pack(pady=10)

        self.select_btn = tk.Button(button_row, text="Select Images", command=self.select_images,
                                    font=("Segoe UI", 12), padx=20, pady=6)
        self.select_btn.pack(side="left", padx=10)

        self.export_btn = tk.Button(button_row, text="Export Predictions", command=self.export_predictions,
                                    font=("Segoe UI", 11), padx=15, pady=5)
        self.export_btn.pack(side="left", padx=10)

        table_frame = tk.Frame(self.root)
        table_frame.pack(pady=10)

        self.tree = ttk.Treeview(table_frame, columns=("Image", "Label", "Confidence"),
                                 show="headings", height=20)
        self.tree.heading("Image", text="Image")
        self.tree.heading("Label", text="Label")
        self.tree.heading("Confidence", text="Confidence")
        self.tree.column("Image", width=220, anchor="w")
        self.tree.column("Label", width=360, anchor="w")
        self.tree.column("Confidence", width=100, anchor="center")
        self.tree.pack()

        self.file_label = tk.Label(self.root, text="", font=("Segoe UI", 10, "italic"))
        self.file_label.pack()

        self.footer = tk.Label(self.root, text="Powered by TensorFlow · MobileNetV2",
                               font=("Segoe UI", 9))
        self.footer.pack(side="bottom", pady=10)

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

        self.root.configure(bg=bg)
        self.title_label.configure(bg=bg, fg=fg)
        self.preview_frame.configure(bg=frame_bg, fg=fg)
        self.scroll_frame.configure(bg=frame_bg)
        self.file_label.configure(bg=bg, fg=fg)
        self.footer.configure(bg=bg, fg=fg)
        self.select_btn.configure(bg=btn_bg, fg="white", activebackground=btn_bg)
        self.export_btn.configure(bg="#27ae60", fg="white", activebackground="#2ecc71")
        self.theme_btn.configure(bg="#444" if self.is_dark else "#ddd", fg="white" if self.is_dark else "black")
        self.style.configure("Treeview", **table_style, font=("Segoe UI", 10), rowheight=26)
        self.style.configure("Treeview.Heading", font=("Segoe UI", 11, "bold"))

    def select_images(self):
        file_paths = filedialog.askopenfilenames(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
        if not file_paths:
            return

        self.current_images = file_paths
        self.tree.delete(*self.tree.get_children())
        for widget in self.scroll_frame.winfo_children():
            widget.destroy()
        self.image_thumbnails.clear()

        for file_path in file_paths:
            self.load_image_and_predict(file_path)

    def handle_drop(self, event):
        file_paths = event.data.strip('{}').split()
        file_paths = [fp.strip('"') for fp in file_paths if os.path.isfile(fp)]
        if file_paths:
            self.current_images = file_paths
            self.tree.delete(*self.tree.get_children())
            for widget in self.scroll_frame.winfo_children():
                widget.destroy()
            self.image_thumbnails.clear()
            for file_path in file_paths:
                self.load_image_and_predict(file_path)

    def load_image_and_predict(self, file_path):
        img = Image.open(file_path).convert("RGB").resize((200, 200))
        img_tk = ImageTk.PhotoImage(img)
        thumb_label = tk.Label(self.scroll_frame, image=img_tk, bg="#eeeeee", bd=1, relief="ridge")
        thumb_label.image = img_tk
        thumb_label.pack(side="left", padx=5, pady=5, fill="y")
        self.image_thumbnails.append(img_tk)

        img_array = image.img_to_array(Image.open(file_path).resize((224, 224)).convert("RGB"))
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        preds = model.predict(img_array)
        decoded = decode_predictions(preds, top=5)[0]

        for tag in decoded:
            label = tag[1].replace("_", " ").title()
            confidence = f"{tag[2] * 100:.2f}%"
            self.tree.insert("", "end", values=(os.path.basename(file_path), label, confidence))

    def export_predictions(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".csv",
                                                 filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        with open(file_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Image", "Label", "Confidence"])
            for row in self.tree.get_children():
                writer.writerow(self.tree.item(row)["values"])


if __name__ == "__main__":
    root = TkinterDnD.Tk()
    app = ImageTaggerApp(root)
    root.mainloop()
