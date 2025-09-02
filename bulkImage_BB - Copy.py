import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
from PIL import Image, ImageTk
import os
import json
import smtplib
from email.message import EmailMessage
import tempfile

class ImageAnnotationTool:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Annotation Tool")

        self.image_paths = []
        self.current_image_index = -1
        self.annotations_map = {}

        self.start_x = self.start_y = None
        self.rect = None
        self.selected_rect = None

        self.canvas = tk.Canvas(self.root, bg="gray", cursor="cross")
        self.canvas.pack(side="left", fill="both", expand=True)

        self.export_frame = tk.Frame(self.root)
        self.export_frame.pack(fill="x")
        tk.Button(self.export_frame, text="Export JSON via Email", command=self.export_json_email, width=25).pack(pady=4)

        self.sidebar = tk.Frame(self.root, width=250, bg="lightgray")
        self.sidebar.pack(side="right", fill="y")

        btn_style = {"fill": "x", "padx": 10, "pady": 2}
        tk.Button(self.sidebar, text="Load Images", command=self.load_images, width=22).pack(**btn_style)
        tk.Button(self.sidebar, text="Save Current", command=self.save_current_annotations, width=22).pack(**btn_style)
        tk.Button(self.sidebar, text="Save All", command=self.save_all_annotations, width=22).pack(**btn_style)

        self.thumbnail_container = tk.Frame(self.sidebar)
        self.thumbnail_container.pack(fill="both", expand=True, padx=5, pady=5)

        self.thumb_canvas = tk.Canvas(self.thumbnail_container, bg="white")
        self.thumb_scrollbar = tk.Scrollbar(self.thumbnail_container, orient="vertical", command=self.thumb_canvas.yview)
        self.thumb_frame = tk.Frame(self.thumb_canvas, bg="white")

        self.thumb_frame.bind("<Configure>", lambda e: self.thumb_canvas.configure(scrollregion=self.thumb_canvas.bbox("all")))
        self.thumb_canvas.create_window((0, 0), window=self.thumb_frame, anchor="nw")
        self.thumb_canvas.configure(yscrollcommand=self.thumb_scrollbar.set)

        self.thumb_canvas.pack(side="left", fill="both", expand=True)
        self.thumb_scrollbar.pack(side="right", fill="y")

        self.thumbnail_labels = []

        self.image_tk = None
        self.original_image = None
        self.current_image_path = None
        self.annotation_rects = []
        self.annotations = []

        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)
        self.canvas.bind("<Button-3>", self.select_existing_rectangle)
        self.root.bind("<Delete>", self.delete_selected_rectangle)

    def load_images(self):
        self.image_paths = filedialog.askopenfilenames(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
        if not self.image_paths:
            return

        for widget in self.thumb_frame.winfo_children():
            widget.destroy()
        self.thumbnail_labels.clear()

        for index, path in enumerate(self.image_paths):
            img = Image.open(path).resize((80, 60))
            img_tk = ImageTk.PhotoImage(img)

            thumb_btn = tk.Button(self.thumb_frame, image=img_tk, text=os.path.basename(path),
                                  compound="top", wraplength=90, width=90, height=90,
                                  relief="groove", bg="white")
            thumb_btn.image = img_tk
            thumb_btn.config(command=lambda i=index: self.load_image_at_index(i))
            thumb_btn.grid(row=index, column=0, padx=5, pady=5, sticky="w")
            self.thumbnail_labels.append(thumb_btn)

        self.load_image_at_index(0)

    def load_image_at_index(self, index):
        if self.current_image_index >= 0:
            self.save_current_annotations()

        self.current_image_index = index
        self.current_image_path = self.image_paths[index]
        self.original_image = Image.open(self.current_image_path)
        self.image_resized = self.original_image.resize((800, 600), Image.LANCZOS)
        self.image_tk = ImageTk.PhotoImage(self.image_resized)

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.image_tk)
        self.annotation_rects.clear()

        self.annotations = self.annotations_map.get(self.current_image_path, [])
        for ann in self.annotations:
            x1, y1, x2, y2 = ann["coordinates"]
            rect = self.canvas.create_rectangle(x1, y1, x2, y2, outline="red", width=2)
            self.annotation_rects.append(rect)

    def save_current_annotations(self):
        if self.current_image_path:
            self.annotations_map[self.current_image_path] = self.annotations.copy()

    def save_all_annotations(self):
        self.save_current_annotations()
        save_path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON files", "*.json")])
        if not save_path:
            return

        data = []
        for path, annots in self.annotations_map.items():
            data.append({
                "image": path,
                "annotations": annots
            })

        with open(save_path, "w") as f:
            json.dump(data, f, indent=4)

        messagebox.showinfo("Saved", "All annotations saved successfully.")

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

        if abs(x2 - x1) < 5 or abs(y2 - y1) < 5:
            self.canvas.delete(self.rect)
            self.rect = None
            return

        label = simpledialog.askstring("Label", "Enter label (e.g., eye, nose, ear):", parent=self.root)
        if label:
            box = {
                "label": label,
                "coordinates": [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
            }
            self.annotations.append(box)
            self.annotation_rects.append(self.rect)
        else:
            self.canvas.delete(self.rect)

        self.rect = None

    def select_existing_rectangle(self, event):
        clicked_items = self.canvas.find_overlapping(event.x, event.y, event.x, event.y)
        for rect_id in self.annotation_rects:
            if rect_id in clicked_items:
                self.canvas.itemconfig(rect_id, outline="blue")
                self.selected_rect = rect_id
            else:
                self.canvas.itemconfig(rect_id, outline="red")

    def delete_selected_rectangle(self, event):
        if self.selected_rect and self.selected_rect in self.annotation_rects:
            index = self.annotation_rects.index(self.selected_rect)
            self.canvas.delete(self.selected_rect)
            del self.annotation_rects[index]
            del self.annotations[index]
            self.selected_rect = None

    def export_json_email(self):
        self.save_current_annotations()

        popup = tk.Toplevel(self.root)
        popup.title("Export JSON via Email")
        popup.geometry("400x400")
        popup.grab_set()

        tk.Label(popup, text="Recipients List:", font=("Arial", 10, "bold")).pack(pady=5)
        recipient_listbox = tk.Listbox(popup, selectmode=tk.MULTIPLE)
        recipient_listbox.pack(fill="both", expand=True, padx=10, pady=5)

        entry_frame = tk.Frame(popup)
        entry_frame.pack(pady=5)
        email_entry = tk.Entry(entry_frame, width=30)
        email_entry.pack(side="left", padx=5)

        def add_recipient():
            email = email_entry.get().strip()
            if email:
                recipient_listbox.insert(tk.END, email)
                email_entry.delete(0, tk.END)

        def remove_selected():
            selected = recipient_listbox.curselection()
            for i in reversed(selected):
                recipient_listbox.delete(i)

        tk.Button(entry_frame, text="+ Add", command=add_recipient, width=10).pack(side="left", padx=5)
        tk.Button(popup, text="- Remove", command=remove_selected, width=15).pack(pady=5)

        def send_email():
            recipients = list(recipient_listbox.get(0, tk.END))
            if not recipients:
                messagebox.showwarning("No Recipients", "Please add at least one recipient.")
                return

            data = []
            for path, annots in self.annotations_map.items():
                data.append({
                    "image": path,
                    "annotations": annots
                })

            with tempfile.NamedTemporaryFile(delete=False, suffix=".json", mode="w", encoding="utf-8") as tmpfile:
                json.dump(data, tmpfile, indent=4)
                tmpfile_path = tmpfile.name

            try:
                SENDER_EMAIL = "singhalarun03@gmail.com"           # <-- Replace with your email
                APP_PASSWORD = "byzr jyeg wcnu rjuo"         # <-- Replace with your app password

                msg = EmailMessage()
                msg["Subject"] = "Image Annotations Export"
                msg["From"] = SENDER_EMAIL
                msg["To"] = ", ".join(recipients)
                msg.set_content("Please find the exported annotations JSON attached.")

                with open(tmpfile_path, "rb") as f:
                    msg.add_attachment(f.read(), maintype="application", subtype="json", filename="annotations.json")

                with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
                    smtp.login(SENDER_EMAIL, APP_PASSWORD)
                    smtp.send_message(msg)

                messagebox.showinfo("Success", f"Email sent to {len(recipients)} recipient(s).")
                popup.destroy()
            except Exception as e:
                messagebox.showerror("Error", f"Failed to send email:\n{str(e)}")

        button_frame = tk.Frame(popup)
        button_frame.pack(pady=10)
        tk.Button(button_frame, text="Send", command=send_email, bg="green", fg="white", width=10).pack(side="left", padx=10)
        tk.Button(button_frame, text="Cancel", command=popup.destroy, width=10).pack(side="left", padx=10)

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageAnnotationTool(root)
    root.mainloop()
