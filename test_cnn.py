import tensorflow as tf
import numpy as np
import cv2
import logging

# --- Configuration ---
MODEL_PATH = 'kolamnet_resnet50_model.keras'
IMAGE_PATH = 'testimg3.jpg'
IMG_SIZE = (224, 224)
CLASS_NAMES = ['chikku', 'freehand', 'padi', 'pulli'] 

# --- 1. Load the trained Keras model ---
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    logging.error(f"Could not load model. Please run train_cnn.py first. Error: {e}")
    exit()

# --- 2. Load and process the image ---
try:
    image = cv2.imread(IMAGE_PATH)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, IMG_SIZE)
    image_batch = np.expand_dims(image, axis=0)
except Exception as e:
    logging.error(f"Could not process image. Check the IMAGE_PATH. Error: {e}")
    exit()

# --- 3. Make a prediction ---
predictions = model.predict(image_batch)
predicted_index = np.argmax(predictions[0])
predicted_category = CLASS_NAMES[predicted_index]
confidence = np.max(predictions[0]) * 100

print("\n" + "="*40)
print(f"🔎 Prediction: The Kolam is of type '{predicted_category}'")
print(f"Confidence: {confidence:.2f}%")
print("="*40)