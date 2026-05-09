from fastapi import FastAPI, UploadFile, File, Form, HTTPException
import uvicorn
import os
import cv2
import numpy as np
from ultralytics import YOLO
from src.predictor import predict_disease

app = FastAPI()

MODEL_PATH = r"D:\FinalYearProject\model\best.pt"
model = None

@app.on_event("startup")
def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        try:
            model = YOLO(MODEL_PATH)
            print("✅ Model loaded successfully")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
    else:
        print(f"❌ Model file not found at {MODEL_PATH}")

@app.get("/")
def home():
    return {"message": "CMAF API is running"}

@app.post("/predict")
async def predict(
    image: UploadFile = File(...),
    temperature: float = Form(...),
    humidity: float = Form(...)
):
    print(f"\n📩 RECEIVED DATA from Frontend:")
    print(f"   - Image: {image.filename}")
    print(f"   - Temperature: {temperature}°C")
    print(f"   - Humidity: {humidity}%")

    global model
    if model is None:
        # Try loading again if it failed briefly or wasn't ready
        load_model()
        if model is None:
            raise HTTPException(status_code=500, detail="Model not initialized")
    
    try:
        # Read image
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img_check = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_check is None:
            raise HTTPException(status_code=400, detail="Could not decode image")

        # Predict
        disease, confidence, solution, annotated_image = predict_disease(model, img_check, temperature, humidity)

        # Save annotated image for easy review locally
        cv2.imwrite("latest_api_prediction.jpg", annotated_image)

        print(f"✅ PREDICTION: {disease} ({confidence:.2f}%)")
        print(f"   - Solution: {solution[:50]}...") # Print first 50 chars
        
        return {
            "disease": disease,
            "confidence": confidence,
            "solution": solution
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
