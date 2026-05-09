import cv2
import numpy as np

# Solutions for the new YOLO classes
DISEASE_SOLUTIONS = {
    "Blotch-apple": "Apply Mancozeb or Zineb before rain. Prune trees to increase airflow.",
    "Healthy-apple": "Plant is healthy. No action required.",
    "Mango-Alternaria": "Spray Copper Oxychloride or Mancozeb. Remove and destroy infected leaves.",
    "Mango-Anthracnose": "Apply Copper fungicide or Carbendazim. Avoid overhead irrigation.",
    "Mango-Black Mould Rot": "Improve ventilation around fruit. Apply suitable fungicide post-harvest.",
    "Mango-Healthy": "Plant is healthy. No action required.",
    "Orange-Blackspot": "Apply Copper fungicides periodically. Remove dead wood from the tree.",
    "Orange-Canker": "Prune infected branches and spray Copper-based bactericides.",
    "Orange-Healthy": "Plant is healthy. No action required.",
    "Orange-greening": "Remove infected trees. Control psyllid populations with insecticides.",
    "Pomegranate-Alternaria": "Spray Mancozeb or Copper Oxychloride.",
    "Pomegranate-Anthracnose": "Apply Tebuconazole + Trifloxystrobin at 15-day intervals.",
    "Pomegranate-Bacterial Blight": "Spray Streptocycline + Copper Oxychloride.",
    "Pomegranate-Healthy": "Plant is healthy. No action required.",
    "Rot-apple": "Remove infected fruit early. Apply appropriate fungicide.",
    "Scab-apple": "Spray Captan, Mancozeb, or Myclobutanil during early growth."
}

def predict_disease(model, image, temperature, humidity):
    """
    Takes image (+ legacy temperature & humidity, which are ignored for YOLO)
    Returns disease name, confidence %, and recommended solution
    """

    # Run inference directly on BGR image (OpenCV default) 
    # as YOLO natively expects OpenCV BGR arrays.
    results = model(image, save=True, project="runs", name="detect", exist_ok=True, verbose=True)
    
    # Extract highest confidence prediction from boxes
    result = results[0]
    
    if len(result.boxes) == 0:
        return "Not Detected", 0.0, "No leaf, fruit, or disease detected in the image. Please try another image.", image

    # Identify the box with the maximum confidence
    best_idx = int(result.boxes.conf.argmax())
    class_index = int(result.boxes.cls[best_idx])
    confidence = float(result.boxes.conf[best_idx]) * 100
    
    disease = result.names[class_index]
    
    # Fallback to a generic response if disease is somehow missing
    solution = DISEASE_SOLUTIONS.get(disease, "Consult a local agricultural expert for treatment.")

    annotated_image = result.plot()

    return disease, confidence, solution, annotated_image
