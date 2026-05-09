import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

# Class names (your pomegranate diseases)
CLASS_NAMES = [
    "Alternaria",
    "Anthracnose",
    "Bacterial_Blight",
    "Cercospora",
    "Healthy"
]

# Solutions
DISEASE_SOLUTIONS = {
    "Alternaria": "Spray Mancozeb or Copper Oxychloride.",
    "Anthracnose": "Apply Tebuconazole + Trifloxystrobin at 15-day intervals.",
    "Bacterial_Blight": "Spray Streptocycline + Copper Oxychloride.",
    "Cercospora": "Use Mancozeb or Copper fungicide.",
    "Healthy": "Plant is healthy. No action required."
}

def predict_disease(model, image, temperature, humidity):
    """
    Takes image + temperature + humidity
    Returns disease name, confidence %, and recommended solution
    """

    # Image preprocessing
    image = cv2.resize(image, (224, 224))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = preprocess_input(image)
    image = np.expand_dims(image, axis=0)

    # Sensor preprocessing (normalize)
    sensor_input = np.array([[temperature / 40.0, humidity / 100.0]])

    # Prediction
    predictions = model.predict(
        {
            "visual_input": image,
            "env_input": sensor_input
        },
        verbose=0
    )

    class_index = np.argmax(predictions)
    confidence = float(predictions[0][class_index]) * 100

    disease = CLASS_NAMES[class_index]
    solution = DISEASE_SOLUTIONS[disease]

    return disease, confidence, solution