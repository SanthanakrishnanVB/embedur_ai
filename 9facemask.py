import os
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from PIL import Image
from sklearn.metrics import classification_report, precision_score, recall_score

# Generate Mock Face Mask Dataset 
def generate_mock_face_data(base_dir='face_mask_dataset', samples_per_class=40):
    """Generates synthetic 224x224 images representing faces with and without masks."""
    classes = ['with_mask', 'without_mask']
    for cls in classes:
        os.makedirs(os.path.join(base_dir, cls), exist_ok=True)
        for i in range(samples_per_class):
            # Base background (skin tone approximation)
            img_array = np.random.randint(180, 230, (224, 224, 3), dtype=np.uint8)
            img_array[:, :, 2] = np.random.randint(130, 160, (224, 224)) # Adjust channel for pink/peach tone
            
            if cls == 'with_mask':
                # Draw a blue/green surgical-like mask box on the lower half
                img_array[120:200, 40:184] = [50, 150, 220] # Blue mask
                # Add a white mask strap line
                img_array[110:130, 20:40] = [240, 240, 240]
                img_array[110:130, 184:204] = [240, 240, 240]
                
            img = Image.fromarray(img_array)
            img.save(os.path.join(base_dir, cls, f"{cls}_{i:03d}.jpg"))
            
    print(f"Step 1: Generated synthetic face-mask dataset at '{base_dir}'.\n")

generate_mock_face_data()


# 2. Load and Preprocess the Dataset 
img_size = (224, 224)
batch_size = 16
data_dir = 'face_mask_dataset'

# Load validation split 80 - 20
train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=img_size,
    batch_size=batch_size
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=img_size,
    batch_size=batch_size
)

class_names = train_ds.class_names
print(f"Target Classes detected: {class_names}\n")

# Performance optimization for dataset pipelines
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(100).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)


# Build Transfer Learning Model (MobileNetV2) 
# Load pretrained MobileNetV2 base weights, discarding the heavy top classifier
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False # Freeze base feature extraction layers

# Define classification head
inputs = tf.keras.Input(shape=(224, 224, 3))
# MobileNetV2 expects inputs normalized between [-1, 1]
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(128, activation='relu')(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(1, activation='sigmoid')(x) # Binary outcome (with_mask vs without_mask)

model = models.Model(inputs, outputs)

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=['accuracy']
)


# Fine-Tune the Network 
print("Step 2: Training classification head...")
model.fit(train_ds, validation_data=val_ds, epochs=3, verbose=1)


#  Evaluation and Inference Speed Benchmark 
print("\nStep 3: Evaluating Precision, Recall, and Inference Speed...")

# Unbatch validation data to extract arrays directly
val_images, val_labels = tuple(zip(*val_ds.unbatch()))
val_images = np.array(val_images)
val_labels = np.array(val_labels)

# Measure Inference Speed (Latency)
num_test_images = len(val_images)
start_time = time.time()
raw_preds = model.predict(val_images, verbose=0)
end_time = time.time()

total_inference_time = (end_time - start_time) * 1000 # in milliseconds
avg_latency_per_img = total_inference_time / num_test_images

# Convert continuous probability values to class boundaries [0 or 1]
pred_labels = (raw_preds > 0.5).astype("int32").flatten()

# Output Results
print("\n" + "="*40)
print("             EVALUATION REPORT")
print("="*40)
print(classification_report(val_labels, pred_labels, target_names=class_names))
print("-"*40)
print(f"Average Inference Latency : {avg_latency_per_img:.2f} ms / image")
print(f"Throughput                : {1000 / avg_latency_per_img:.1f} frames per second (FPS)")
print("="*40)