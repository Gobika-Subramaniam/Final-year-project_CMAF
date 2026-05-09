import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np

# Define the path to your model file
model_path = 'CMAF_Net_Final.h5'

# Load the model
try:
    model = load_model(model_path)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
