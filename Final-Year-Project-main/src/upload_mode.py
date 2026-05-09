import cv2
import tkinter as tk
from tkinter import filedialog
from src.predictor import predict_disease


def upload_image_flow(model):
    # Create Tk root and keep reference
    root = tk.Tk()
    root.withdraw()          # Hide root window
    root.attributes('-topmost', True)  # Bring dialog to front
    root.update()            # Ensure window is initialized

    # Open file explorer
    image_path = filedialog.askopenfilename(
        parent=root,
        title="Select Pomegranate Leaf Image",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png")
        ]
    )

    # Destroy Tk root AFTER selection
    root.destroy()

    if not image_path:
        print("❌ No image selected")
        return

    # Read image
    image = cv2.imread(image_path)
    if image is None:
        print("❌ Failed to load image")
        return

    # Manual sensor inputs
    temperature = float(input("Enter Temperature (°C): "))
    humidity = float(input("Enter Humidity (%): "))

    # Predict
    disease, confidence, solution, annotated_image = predict_disease(
        model, image, temperature, humidity
    )

    # Display result
    print("\n===== PREDICTION RESULT =====")
    print("Disease        :", disease)
    print("Confidence     :", f"{confidence:.2f}%")
    print("Recommendation :", solution)

    cv2.imshow("Uploaded Pomegranate Leaf Image", annotated_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()