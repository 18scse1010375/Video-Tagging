import os
import csv
import smtplib
import tempfile
import tkinter as tk
from tkinter import filedialog, ttk, Canvas, Frame, messagebox
from tkinterdnd2 import DND_FILES, TkinterDnD
from PIL import Image, ImageTk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from fpdf import FPDF
from email.message import EmailMessage
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image

# Load pre-trained model
model = MobileNetV2(weights="imagenet")

class ImageTaggerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Image Tagging Tool (Batch Enabled)")
        self.root.geometry("1200x800")
        self.is_dark = True
        self.current_images = []
        self.predictions = []

        self.setup_styles()

        self.main_canvas = Canvas(self.root)
        self.main_canvas.pack(side="left", fill="both", expand=True)
        self.main_v_scroll = tk.Scrollbar(self.root, orient="vertical", command=self.main_canvas.yview)
        self.main_v_scroll.pack(side="right", fill="y")
        self.main_canvas.configure(yscrollcommand=self.main_v_scroll.set)

        self.content_frame = Frame(self.main_canvas)
        self.main_canvas.create_window((0, 0), window=self.content_frame, anchor="nw")
        self.content_frame.bind("<Configure>", lambda e: self.main_canvas.configure(scrollregion=self.main_canvas.bbox("all")))

        self.build_ui()
        self.apply_theme()

        self.root.drop_target_register(DND_FILES)
        self.root.dnd_bind('<<Drop>>', self.handle_drop)

    def setup_styles(self):
        self.style = ttk.Style()
        self.style.theme_use("clam")

    def build_ui(self):
        self.theme_btn = tk.Button(self.content_frame, text="🌙 Toggle Theme", command=self.toggle_theme,
                                   font=("Segoe UI", 10), padx=10, pady=4)
        self.theme_btn.pack(anchor="ne", pady=5, padx=10)

        self.title_label = tk.Label(self.content_frame, text="AI Image Tagging Tool (Batch Enabled)",
                                    font=("Segoe UI", 20, "bold"))
        self.title_label.pack(pady=(10, 5), anchor="w", padx=20)

        self.button_row = tk.Frame(self.content_frame)
        self.button_row.pack(pady=10, anchor="w", padx=20)

        self.select_btn = tk.Button(self.button_row, text="Select Images", command=self.select_images,
                                    font=("Segoe UI", 12), padx=20, pady=6)
        self.select_btn.pack(side="left", padx=10)

        self.export_btn = tk.Button(self.button_row, text="Export Predictions", command=self.export_predictions,
                                    font=("Segoe UI", 11), padx=15, pady=5)
        self.export_btn.pack(side="left", padx=10)

        self.export_pdf_btn = tk.Button(self.button_row, text="Export as PDF", command=self.export_as_pdf,
                                        font=("Segoe UI", 11), padx=15, pady=5)
        self.export_pdf_btn.pack(side="left", padx=10)

        self.preview_frame = None
        self.chart_outer_frame = None

        self.file_label = tk.Label(self.content_frame, text="", font=("Segoe UI", 10, "italic"))
        self.file_label.pack(anchor="w", padx=20)

        self.footer = tk.Label(self.content_frame, text="Powered by TensorFlow · MobileNetV2",
                               font=("Segoe UI", 9))
        self.footer.pack(side="bottom", pady=(10, 30))

    def toggle_theme(self):
        self.is_dark = not self.is_dark
        self.apply_theme()

    def apply_theme(self):
        bg = "#1e1e1e" if self.is_dark else "#f7f7f7"
        fg = "#ffffff" if self.is_dark else "#000000"
        btn_bg = "#2980b9" if self.is_dark else "#0078d7"
        self.root.configure(bg=bg)
        self.content_frame.configure(bg=bg)
        self.title_label.configure(bg=bg, fg=fg)
        self.file_label.configure(bg=bg, fg=fg)
        self.footer.configure(bg=bg, fg=fg)
        self.select_btn.configure(bg=btn_bg, fg="white")
        self.export_btn.configure(bg="#27ae60", fg="white")
        self.export_pdf_btn.configure(bg="#8e44ad", fg="white")
        self.theme_btn.configure(bg="#444" if self.is_dark else "#ddd", fg="white" if self.is_dark else "black")

    def select_images(self):
        file_paths = filedialog.askopenfilenames(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png")])
        if not file_paths:
            return

        self.current_images = file_paths
        self.predictions.clear()

        if self.preview_frame:
            self.preview_frame.destroy()
        if self.chart_outer_frame:
            self.chart_outer_frame.destroy()

        self.preview_frame = tk.LabelFrame(self.content_frame, text="Image Previews", font=("Segoe UI", 11, "bold"), height=250)
        self.preview_frame.pack(padx=20, pady=10, fill="x")
        self.preview_frame.pack_propagate(False)

        canvas = tk.Canvas(self.preview_frame, height=250, borderwidth=0)
        self.scroll_frame = tk.Frame(canvas)
        scrollbar = tk.Scrollbar(self.preview_frame, orient="horizontal", command=canvas.xview)
        canvas.configure(xscrollcommand=scrollbar.set)
        scrollbar.pack(side="bottom", fill="x")
        canvas.pack(side="top", fill="both", expand=True)
        canvas.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        self.scroll_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))

        self.chart_outer_frame = tk.Frame(self.content_frame)
        self.chart_outer_frame.pack(fill="x", expand=True, padx=20, pady=(10, 30))

        self.chart_inner_frame = tk.Frame(self.chart_outer_frame)
        self.chart_inner_frame.pack(fill="x", expand=True)
        self.chart_inner_frame.grid_propagate(True)

        self.image_thumbnails = []
        self.chart_row = 0
        self.chart_col = 0

        self.update_chart_grid(file_paths)

    def update_chart_grid(self, file_paths):
        width = self.root.winfo_width()
        charts_per_row = 3 if width >= 1000 else 2

        for file_path in file_paths:
            self.load_image_and_predict(file_path, charts_per_row)

    def handle_drop(self, event):
        file_paths = event.data.strip('{}').split()
        file_paths = [fp.strip('"') for fp in file_paths if os.path.isfile(fp)]
        if file_paths:
            self.select_images_from_list(file_paths)

    def select_images_from_list(self, file_paths):
        self.current_images = file_paths
        self.predictions.clear()
        for widget in self.scroll_frame.winfo_children():
            widget.destroy()
        for widget in self.chart_inner_frame.winfo_children():
            widget.destroy()
        self.image_thumbnails.clear()
        self.chart_row = 0
        self.chart_col = 0
        self.update_chart_grid(file_paths)

    def load_image_and_predict(self, file_path, charts_per_row):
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

        labels = []
        confidences = []

        for tag in decoded:
            label = tag[1].replace("_", " ").title()
            confidence = tag[2] * 100
            labels.append(label)
            confidences.append(confidence)
            self.predictions.append((os.path.basename(file_path), label, confidence))

        self.plot_bar_chart(labels, confidences, os.path.basename(file_path), charts_per_row)

    def plot_bar_chart(self, labels, confidences, title, charts_per_row):
        fig, ax = plt.subplots(figsize=(3.8, 2.4))
        ax.barh(labels, confidences, color="#3498db")
        ax.set_xlim(0, 100)
        ax.set_title(title)
        ax.set_xlabel("Confidence (%)")
        fig.tight_layout()

        chart = FigureCanvasTkAgg(fig, master=self.chart_inner_frame)
        widget = chart.get_tk_widget()
        widget.grid(row=self.chart_row, column=self.chart_col, padx=10, pady=10, sticky="nw")
        chart.draw()

        self.chart_col += 1
        if self.chart_col >= charts_per_row:
            self.chart_col = 0
            self.chart_row += 1

    def export_predictions(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        with open(file_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Image", "Label", "Confidence"])
            for pred in self.predictions:
                writer.writerow([pred[0], pred[1], f"{pred[2]:.2f}%"])

    def export_as_pdf(self):
        def send_email():
            emails = [entry.get().strip() for entry in email_entries if entry.get().strip()]
            if not emails:
                messagebox.showerror("Error", "Please enter at least one email address.")
                return

            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=15)
            pdf.add_page()
            pdf.set_font("Arial", size=12)
            pdf.cell(200, 10, txt="AI Image Predictions", ln=True, align="C")
            pdf.ln(10)
            for img, label, conf in self.predictions:
                pdf.cell(200, 10, txt=f"{img} -> {label} ({conf:.2f}%)", ln=True)

            tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            pdf.output(tmp_file.name)

            try:
                with smtplib.SMTP('smtp.gmail.com', 587) as server:
                    server.starttls()
                    server.login("singhalarun03@gmail.com", "byzr jyeg wcnu rjuo")
                    for email in emails:
                        msg = EmailMessage()
                        msg['Subject'] = "AI Image Tagging Predictions"
                        msg['From'] = "singhalarun03@gmail.com"
                        msg['To'] = email
                        msg.set_content("Attached is the PDF of your image predictions.")

                        with open(tmp_file.name, 'rb') as f:
                            msg.add_attachment(f.read(), maintype='application', subtype='pdf', filename="predictions.pdf")

                        server.send_message(msg)

                messagebox.showinfo("Success", "PDF sent successfully!")
                email_window.destroy()

            except Exception as e:
                messagebox.showerror("Error", f"Failed to send email:\n{e}")

        def add_email_field():
            new_entry = tk.Entry(email_fields_frame, font=("Segoe UI", 11), width=35)
            new_entry.pack(pady=4)
            email_entries.append(new_entry)

        def remove_email_field():
            if email_entries:
                entry = email_entries.pop()
                entry.destroy()

        email_window = tk.Toplevel(self.root)
        email_window.title("Send Predictions as PDF")
        email_window.geometry("420x350")
        email_window.resizable(False, False)
        email_window.grab_set()

        tk.Label(email_window, text="Enter recipient email(s):", font=("Segoe UI", 11, "bold")).pack(pady=(15, 5))
        email_fields_frame = tk.Frame(email_window)
        email_fields_frame.pack(pady=(0, 10))

        email_entries = []
        add_email_field()

        button_frame = tk.Frame(email_window)
        button_frame.pack(pady=5)

        add_btn = tk.Button(button_frame, text="+ Add Recipient", font=("Segoe UI", 10), bg="#3498db", fg="white",
                            command=add_email_field)
        add_btn.grid(row=0, column=0, padx=5)

        remove_btn = tk.Button(button_frame, text="- Remove Last", font=("Segoe UI", 10), bg="#e74c3c", fg="white",
                               command=remove_email_field)
        remove_btn.grid(row=0, column=1, padx=5)

        send_btn = tk.Button(email_window, text="Send PDF", font=("Segoe UI", 11), bg="#27ae60", fg="white", padx=10, pady=4, command=send_email)
        send_btn.pack(pady=10)

if __name__ == "__main__":
    root = TkinterDnD.Tk()
    app = ImageTaggerApp(root)
    root.mainloop()
