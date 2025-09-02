import os
import csv
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions

# Load model
model = MobileNetV2(weights='imagenet')

# Folder of images
image_folder = r"C://Users//Arun.Singhal//Downloads//images"  # ← Change this to your folder
output_csv = "tagging_results.csv"

# Prepare CSV output
with open(output_csv, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['Image', 'Tag1', 'Prob1', 'Tag2', 'Prob2', 'Tag3', 'Prob3'])

    for filename in os.listdir(image_folder):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(image_folder, filename)
            try:
                img = image.load_img(img_path, target_size=(224, 224))
                img_array = image.img_to_array(img)
                img_array = np.expand_dims(img_array, axis=0)
                img_array = preprocess_input(img_array)

                preds = model.predict(img_array)
                decoded = decode_predictions(preds, top=3)[0]
                row = [filename]
                for tag in decoded:
                    row.extend([tag[1], f"{tag[2]*100:.2f}%"])
                writer.writerow(row)
                print(f"[INFO] Processed: {filename}")
            except Exception as e:
                print(f"[ERROR] Failed: {filename} → {e}")

print(f"[DONE] Results saved to: {output_csv}")
