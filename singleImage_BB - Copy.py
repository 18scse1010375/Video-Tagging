import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
from PIL import Image, ImageTk
import json

class ImageAnnotationTool:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Annotation Tool")

        self.canvas = tk.Canvas(self.root, bg="gray")
        self.canvas.pack(fill="both", expand=True)

        self.btn_frame = tk.Frame(self.root)
        self.btn_frame.pack(fill="x")

        self.select_btn = tk.Button(self.btn_frame, text="Select Image", command=self.select_image)
        self.select_btn.pack(side="left", padx=10, pady=5)

        self.save_btn = tk.Button(self.btn_frame, text="Save Annotations", command=self.save_annotations)
        self.save_btn.pack(side="left", padx=10, pady=5)

        self.image_path = None
        self.original_image = None
        self.image_tk = None
        self.annotations = []

        self.start_x = self.start_y = None
        self.rect = None

        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)

    def select_image(self):
        self.image_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if not self.image_path:
            return

        self.original_image = Image.open(self.image_path)
        self.image_resized = self.original_image.resize((800, 600), Image.LANCZOS)
        self.image_tk = ImageTk.PhotoImage(self.image_resized)

        self.canvas.delete("all")  # Clear canvas
        self.canvas.create_image(0, 0, anchor="nw", image=self.image_tk)
        self.annotations.clear()

    def on_mouse_down(self, event):
        self.start_x = event.x
        self.start_y = event.y
        self.rect = self.canvas.create_rectangle(self.start_x, self.start_y, self.start_x, self.start_y, outline="red", width=2)

    def on_mouse_drag(self, event):
        if self.rect:
            self.canvas.coords(self.rect, self.start_x, self.start_y, event.x, event.y)

    def on_mouse_up(self, event):
        if not self.rect:
            return

        x1, y1 = self.start_x, self.start_y
        x2, y2 = event.x, event.y

        label = simpledialog.askstring("Tag Region", "Enter label (e.g., eye, nose, ear):", parent=self.root)
        if label:
            box = {
                "label": label,
                "coordinates": [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            }
            self.annotations.append(box)
        else:
            self.canvas.delete(self.rect)

        self.rect = None

    def save_annotations(self):
        if not self.annotations:
            messagebox.showwarning("No Annotations", "No annotations to save.")
            return

        save_path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files", "*.json")])
        if not save_path:
            return

        data = {
            "image": self.image_path,
            "annotations": self.annotations
        }

        with open(save_path, "w") as f:
            json.dump(data, f, indent=4)

        messagebox.showinfo("Saved", "Annotations saved successfully.")

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageAnnotationTool(root)
    root.mainloop()
