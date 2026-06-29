import json
import os
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10

train_dir = "dataset/train"
val_dir = "dataset/val"
test_dir = "dataset/test"

# Verify dataset exists
for d in [train_dir, val_dir, test_dir]:
    if not os.path.exists(d):
        print(f"ERROR: {d} not found!")
        print("Please download the dataset from Kaggle and place it in the dataset folder.")
        print("Dataset: https://www.kaggle.com/datasets/obulisainaren/retinal-oct-c8")
        exit(1)

# Data augmentation for training
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

val_gen = ImageDataGenerator(rescale=1./255)
test_gen = ImageDataGenerator(rescale=1./255)

print("Loading training data...")
train_data = train_gen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

print("Loading validation data...")
val_data = val_gen.flow_from_directory(
    val_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

print("Loading test data...")
test_data = test_gen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# Save class indices
with open("classes.json", "w") as f:
    json.dump(train_data.class_indices, f)

print(f"\nClasses found: {list(train_data.class_indices.keys())}")
print(f"Number of classes: {train_data.num_classes}")

# Build model
base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)

output = Dense(train_data.num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel Summary:")
model.summary()

print("\nStarting training...")
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS
)

print("\nEvaluating on test set...")
test_loss, test_acc = model.evaluate(test_data)
print(f"\nTest Accuracy: {test_acc*100:.2f}%")

# Save model
model.save("retinal_model.keras")
print("\nModel saved as retinal_model.keras")

# Plot accuracy graph
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Training Accuracy", marker='o')
plt.plot(history.history["val_accuracy"], label="Validation Accuracy", marker='o')
plt.legend()
plt.title("Model Accuracy Over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.grid(True, alpha=0.3)
plt.savefig("accuracy_graph.png", dpi=150, bbox_inches='tight')
print("Accuracy graph saved as accuracy_graph.png")

print("\n" + "="*50)
print("MODEL SAVED SUCCESSFULLY!")
print("="*50)
