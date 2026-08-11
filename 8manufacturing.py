import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

# Mock Dataset Generation 
def create_mock_factory_data(base_dir='factory_data', samples_per_class=50):
    """Generates synthetic images of 'pass' and 'fail' products."""
    classes = ['pass', 'fail']
    for cls in classes:
        os.makedirs(os.path.join(base_dir, cls), exist_ok=True)
        for i in range(samples_per_class):
            # Base color: Greyish for 'pass', reddish tint for 'fail' defects
            if cls == 'pass':
                color = np.random.randint(100, 150, (128, 128, 3), dtype=np.uint8)
            else:
                color = np.random.randint(150, 200, (128, 128, 3), dtype=np.uint8)
                color[:, :, 0] = 255 # Add strong red defect channel
                
            img = Image.fromarray(color)
            img.save(os.path.join(base_dir, cls, f"{cls}_{i:03d}.jpg"))
    print(f"Step 1: Mock factory dataset generated at '{base_dir}'.\n")

create_mock_factory_data()

# Data Loading & Preprocessing 
batch_size = 16
img_height, img_width = 128, 128
data_dir = 'factory_data'

# Load training split 80
train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

# Load validation split 20
val_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

class_names = train_ds.class_names
print(f"Detected classes: {class_names}\n")

# Optimize datasets for performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(100).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Data Augmentation Pipeline 
data_augmentation = tf.keras.Sequential([
  layers.RandomFlip("horizontal_and_vertical"),
  layers.RandomRotation(0.1),
  layers.RandomContrast(0.2)
], name="augmentation_pipeline")

# Model Architecture Design 
model = models.Sequential([
    # Augmentation
    data_augmentation,
    # Rescaling (Normalization)
    layers.Rescaling(1./255, input_shape=(img_height, img_width, 3)),
    # Convolutional Feature Extraction
    layers.Conv2D(16, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    # Classification Head
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid') # Binary classification (Pass vs Fail)
])

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=['accuracy', tf.keras.metrics.Recall(name='recall')]
)

#  Training 
print("Step 2: Commencing model training...")
epochs = 5 # Kept low for rapid prototyping
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    verbose=1
)
# Evaluation 
print("\nStep 3: Evaluating pipeline on validation data...")
# Extract true labels and images from validation dataset
val_images, val_labels = tuple(zip(*val_ds.unbatch()))
val_images = np.array(val_images)
val_labels = np.array(val_labels)

# Generate predictions
predictions = model.predict(val_images, verbose=0)
pred_labels = (predictions > 0.5).astype("int32").flatten()

print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(val_labels, pred_labels, target_names=class_names))

print("--- CONFUSION MATRIX ---")
cm = confusion_matrix(val_labels, pred_labels)
print(f"True {class_names[0]} (Defect):  {cm[0][0]} Correct, {cm[0][1]} Missed")
print(f"True {class_names[1]} (Normal):  {cm[1][0]} False Alarms, {cm[1][1]} Correct")