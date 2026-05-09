from src.model_loader import load_cmaf_model
from src.upload_mode import upload_image_flow
from src.camera_mode import camera_flow
import os

MODEL_PATH = r"D:\FinalYearProject\model\Model.h5"

def main():
    print("Checking model path...")
    print("Model exists:", os.path.exists(MODEL_PATH))

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("❌ Model file not found. Check the path.")

    print("\nLoading model...")
    model = load_cmaf_model(MODEL_PATH)
    print("✅ Model loaded successfully")

    print("\nChoose Mode:")
    print("1 - Live Camera")
    print("2 - Upload Image")
    print("3 - Start API Server (Mobile App)")

    choice = input("Enter choice: ").strip()

    if choice == "1":
        camera_flow(model)
    elif choice == "2":
        upload_image_flow(model)
    elif choice == "3":
        print("\n🚀 Starting API Server for Frontend...")
        import uvicorn
        # Prevent reload=True inside this script to avoid recursion issues, or ensure it's safe.
        # However, for safety in this specific script context:
        uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
    else:
        print("❌ Invalid choice")

if __name__ == "__main__":
    main()