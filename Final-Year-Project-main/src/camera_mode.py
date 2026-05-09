import cv2
from src.predictor import predict_disease


def camera_flow(model):
    cap = cv2.VideoCapture(0)

    print("\n📷 Live Camera Started")
    print("Press SPACE to capture image")
    print("Press ESC to exit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Camera not working")
            break

        cv2.imshow("Live Camera", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # SPACE key
            break
        elif key == 27:  # ESC key
            cap.release()
            cv2.destroyAllWindows()
            return

    cap.release()
    cv2.destroyAllWindows()

    # Manual sensor input
    temperature = float(input("Enter Temperature (°C): "))
    humidity = float(input("Enter Humidity (%): "))

    # Prediction
    disease, confidence, solution, annotated_frame = predict_disease(
        model, frame, temperature, humidity
    )

    print("\n===== RESULT =====")
    print("Disease        :", disease)
    print("Confidence     :", f"{confidence:.2f}%")
    print("Recommendation :", solution)

    cv2.imshow("Captured Pomegranate Leaf", annotated_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()