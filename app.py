import os
import json
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request, flash
from werkzeug.utils import secure_filename
from tensorflow.keras.preprocessing import image

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = Flask(__name__)
app.secret_key = 'retinal_oct_secret_key_2024'

UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global variables for model and classes
model = None
classes = {}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model_once():
    global model, classes
    if model is None:
        if not os.path.exists("retinal_model.keras"):
            return False, "Model not found. Please run train.py first."
        if not os.path.exists("classes.json"):
            return False, "Classes file not found. Please run train.py first."

        model = tf.keras.models.load_model("retinal_model.keras")

        with open("classes.json", "r") as f:
            class_dict = json.load(f)
        classes = {v: k for k, v in class_dict.items()}
    return True, "OK"

@app.route("/", methods=["GET", "POST"])
def home():
    model_loaded, message = load_model_once()

    if not model_loaded:
        return render_template("index.html", error=message)

    if request.method == "POST":
        if "image" not in request.files:
            flash("No file selected")
            return render_template("index.html", error="No file selected")

        file = request.files["image"]

        if file.filename == "":
            flash("No file selected")
            return render_template("index.html", error="No file selected")

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            try:
                img = image.load_img(filepath, target_size=(224, 224))
                img = image.img_to_array(img)
                img = img / 255.0
                img = np.expand_dims(img, axis=0)

                prediction = model.predict(img, verbose=0)
                index = np.argmax(prediction)

                disease = classes[index]
                confidence = round(float(np.max(prediction)) * 100, 2)

                # Get top 3 predictions for display
                top_indices = np.argsort(prediction[0])[-3:][::-1]
                top_predictions = []
                for idx in top_indices:
                    prob = round(float(prediction[0][idx]) * 100, 2)
                    top_predictions.append({
                        'disease': classes[idx],
                        'confidence': prob
                    })

                return render_template(
                    "result.html",
                    disease=disease,
                    confidence=confidence,
                    image=filepath,
                    top_predictions=top_predictions
                )

            except Exception as e:
                flash(f"Error processing image: {str(e)}")
                return render_template("index.html", error=f"Error processing image: {str(e)}")
        else:
            flash("Invalid file type. Please upload an image (PNG, JPG, JPEG, GIF, BMP)")
            return render_template("index.html", error="Invalid file type")

    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

if __name__ == "__main__":
    print("="*60)
    print("  Retinal OCT Disease Detection System")
    print("="*60)
    print("\nStarting Flask server...")
    print("Open your browser and go to: http://127.0.0.1:5000")
    print("\nPress CTRL+C to stop the server\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
