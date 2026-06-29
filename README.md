# Retinal OCT Disease Detection System

## MSc IT Project - Deep Learning Classification

An AI-powered web application for classifying retinal OCT (Optical Coherence Tomography) images into 8 disease categories using EfficientNetB0 deep learning model.

---

## Features

- **8-Class Classification**: Detects AMD, CNV, CSR, DME, DR, DRUSEN, MH, and NORMAL conditions
- **Web Interface**: Modern, responsive UI with drag-and-drop image upload
- **Confidence Scores**: Displays prediction confidence with visual progress bars
- **Top-3 Predictions**: Shows all probability scores for transparency
- **Pre-trained Model**: Uses EfficientNetB0 with ImageNet weights for transfer learning

---

## Dataset

**Source**: [Kaggle - Retinal OCT C8 Dataset](https://www.kaggle.com/datasets/obulisainaren/retinal-oct-c8)

| Class | Description | Train | Val | Test | Total |
|-------|-------------|-------|-----|------|-------|
| AMD | Age-related Macular Degeneration | 2,300 | 350 | 350 | 3,000 |
| CNV | Choroidal Neovascularization | 2,300 | 350 | 350 | 3,000 |
| CSR | Central Serous Retinopathy | 2,300 | 350 | 350 | 3,000 |
| DME | Diabetic Macular Edema | 2,300 | 350 | 350 | 3,000 |
| DR | Diabetic Retinopathy | 2,300 | 350 | 350 | 3,000 |
| DRUSEN | Yellow Retinal Deposits | 2,300 | 350 | 350 | 3,000 |
| MH | Macular Hole | 2,300 | 350 | 350 | 3,000 |
| NORMAL | Healthy Retina | 2,300 | 350 | 350 | 3,000 |
| **Total** | | **18,400** | **2,800** | **2,800** | **24,000** |

---

## Project Structure

```
Retinal_Disorder_Detection/
|
├── app.py                  # Flask web application
├── train.py                # Model training script
├── predict.py              # CLI prediction script
├── requirements.txt        # Python dependencies
├── README.md              # This file
|
├── retinal_model.keras     # Trained model (generated after training)
├── classes.json            # Class labels (generated after training)
├── accuracy_graph.png      # Training accuracy graph (generated after training)
|
├── dataset/               # Dataset folder (YOU MUST ADD THIS)
│   ├── train/
│   ├── val/
│   └── test/
│
├── static/
│   ├── uploads/            # Uploaded images
│   └── css/
│       └── style.css      # Application styles
│
└── templates/
    ├── index.html         # Upload page
    ├── result.html        # Prediction result page
    └── about.html         # About page
```

---

## Setup Instructions

### Step 1: Download the Dataset

1. Go to [Kaggle Dataset](https://www.kaggle.com/datasets/obulisainaren/retinal-oct-c8)
2. Download the dataset
3. Extract and place the `train`, `val`, and `test` folders inside the `dataset/` folder

Your dataset folder should look like:
```
dataset/
├── train/
│   ├── AMD/
│   ├── CNV/
│   ├── CSR/
│   ├── DME/
│   ├── DR/
│   ├── DRUSEN/
│   ├── MH/
│   └── NORMAL/
├── val/
│   └── [same 8 folders]
└── test/
    └── [same 8 folders]
```

### Step 2: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Note: TensorFlow installation may take 10-20 minutes. Ensure you have at least 5GB free disk space.

### Step 3: Train the Model

```bash
python train.py
```

Expected output:
```
Found 18400 images belonging to 8 classes.
Found 2800 images belonging to 8 classes.
Found 2800 images belonging to 8 classes.

Epoch 1/10
...
Epoch 10/10

Test Accuracy: XX.XX%
MODEL SAVED SUCCESSFULLY!
```

This will create:
- `retinal_model.keras` - The trained model
- `classes.json` - Class label mappings
- `accuracy_graph.png` - Training visualization

### Step 4: Test CLI Prediction (Optional)

```bash
python predict.py
```

Enter an image path when prompted:
```
Enter image path: dataset/test/AMD/amd_test_1001.jpg

========================================
Disease:    AMD
Confidence: 97.85%
========================================

Top 3 Predictions:
  1. AMD: 97.85%
  2. DRUSEN: 1.23%
  3. NORMAL: 0.52%
```

### Step 5: Run the Web Application

```bash
python app.py
```

Open your browser and go to:
```
http://127.0.0.1:5000
```

---

## Usage

1. Open the web interface at `http://127.0.0.1:5000`
2. Click "Choose File" or drag and drop a retinal OCT image
3. Click "Predict Disease"
4. View the detected condition with confidence score and probability breakdown

---

## Model Architecture

```
EfficientNetB0 (ImageNet weights, frozen)
    |
GlobalAveragePooling2D
    |
Dense(256, ReLU)
    |
Dropout(0.5)
    |
Dense(8, Softmax)
```

- **Input**: 224x224x3 RGB images
- **Optimizer**: Adam
- **Loss**: Categorical Crossentropy
- **Metrics**: Accuracy
- **Epochs**: 10
- **Batch Size**: 32

---

## System Requirements

- Python 3.9+
- 8GB+ RAM (16GB recommended)
- 10GB+ free disk space
- GPU optional (training will be faster with CUDA)

---

## Troubleshooting

### TensorFlow Installation Issues
```bash
# If pip install fails, try:
pip install tensorflow-cpu==2.16.1
```

### Out of Memory During Training
Reduce batch size in `train.py`:
```python
BATCH_SIZE = 16  # or 8
```

### Model Not Found Error
Make sure you run `train.py` before `predict.py` or `app.py`.

### Dataset Not Found
Ensure the dataset is placed in the `dataset/` folder with the exact folder structure shown above.

---

## Citation

```
Obuli Sai Naren. (2021). Retinal OCT Image Classification - C8 Dataset [Data set]. Kaggle.
https://doi.org/10.34740/KAGGLE/DSV/2736749
```

---

## License

This project is for educational purposes (MSc IT). The dataset is provided by Obuli Sai Naren on Kaggle.
