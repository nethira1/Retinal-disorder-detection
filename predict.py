import json
import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing import image

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Check if model exists
if not os.path.exists("retinal_model.keras"):
    print("ERROR: retinal_model.keras not found!")
    print("Please run train.py first to train the model.")
    exit(1)

if not os.path.exists("classes.json"):
    print("ERROR: classes.json not found!")
    print("Please run train.py first.")
    exit(1)

print("Loading model...")
model = tf.keras.models.load_model("retinal_model.keras")

with open("classes.json", "r") as f:
    class_dict = json.load(f)

classes = {v: k for k, v in class_dict.items()}

print(f"\nAvailable classes: {list(class_dict.keys())}")
print("-" * 40)

while True:
    img_path = input("\nEnter image path (or 'quit' to exit): ").strip()

    if img_path.lower() == 'quit':
        print("Exiting...")
        break

    if not os.path.exists(img_path):
        print(f"ERROR: File not found: {img_path}")
        continue

    try:
        img = image.load_img(img_path, target_size=(224, 224))
        img = image.img_to_array(img)
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img, verbose=0)
        index = np.argmax(prediction)
        confidence = float(np.max(prediction)) * 100

        print("\n" + "="*40)
        print(f"Disease:    {classes[index]}")
        print(f"Confidence: {round(confidence, 2)}%")
        print("="*40)

        # Show top 3 predictions
        top_indices = np.argsort(prediction[0])[-3:][::-1]
        print("\nTop 3 Predictions:")
        for i, idx in enumerate(top_indices, 1):
            prob = float(prediction[0][idx]) * 100
            print(f"  {i}. {classes[idx]}: {prob:.2f}%")

    except Exception as e:
        print(f"ERROR: {e}")
