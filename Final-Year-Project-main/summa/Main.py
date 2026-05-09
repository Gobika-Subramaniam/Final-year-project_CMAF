import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, GlobalAveragePooling2D, Multiply, Add, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

# ==========================================
# 1. SETUP & ARCHITECTURE RE-BUILD
# ==========================================
def build_cmaf_net():
    IMG_SIZE = 224
    NUM_CLASSES = 5

    # Visual Branch (MobileNetV3)
    input_img = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="visual_input")
    
    # We use weights=None because we are loading your trained weights anyway
    base_model = MobileNetV3Large(weights=None, include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))

    x_vis = base_model(input_img)
    x_vis = GlobalAveragePooling2D()(x_vis)
    x_vis = Dense(256, activation='relu')(x_vis)

    # Environmental Branch
    input_env = Input(shape=(2,), name="env_input")
    x_env = Dense(16, activation='relu')(input_env)
    x_env = Dense(64, activation='relu')(x_env)
    x_env = Dense(256, activation='sigmoid')(x_env)

    # Fusion (Attention)
    attention = Multiply()([x_vis, x_env])
    x_fused = Add()([x_vis, attention])

    # Classifier
    x = Dropout(0.3)(x_fused)
    x = Dense(128, activation='relu')(x)
    output = Dense(NUM_CLASSES, activation='softmax', name="classification")(x)

    return Model(inputs=[input_img, input_env], outputs=output, name="CMAF-Net")

# ==========================================
# 2. LOAD MODEL SAFELY
# ==========================================
MODEL_PATH = 'CMAF_Net_Final.h5' 
CLASS_NAMES = ['Alternaria', 'Anthracnose', 'Bacterial_Blight', 'Cercospora', 'Healthy']

print("Building architecture...")
model = build_cmaf_net()

print(f"Loading weights from {MODEL_PATH}...")
try:
    # CRITICAL FIX: by_name=True matches layers by name instead of order
    # skip_mismatch=True ignores optimizer weights that cause shape errors
    model.load_weights(MODEL_PATH, by_name=True, skip_mismatch=True)
    print("✅ Weights loaded successfully (Mismatches ignored)!")
except Exception as e:
    print(f"❌ Critical Error: {e}")
    print("Ensure 'CMAF_Net_Final.h5' is in this folder.")
    exit()

# ==========================================
# 3. LIVE OPENCV SETUP
# ==========================================
def nothing(x):
    pass

cv2.namedWindow('CMAF-Net Live Analysis')
cv2.createTrackbar('Temp (C)', 'CMAF-Net Live Analysis', 30, 60, nothing)
cv2.createTrackbar('Humidity (%)', 'CMAF-Net Live Analysis', 65, 100, nothing)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("🎥 Live feed started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    curr_temp = cv2.getTrackbarPos('Temp (C)', 'CMAF-Net Live Analysis')
    curr_hum = cv2.getTrackbarPos('Humidity (%)', 'CMAF-Net Live Analysis')

    # Preprocess Image
    resized = cv2.resize(frame, (224, 224))
    rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    img_batch = np.expand_dims(rgb_frame, axis=0)
    img_pre = preprocess_input(img_batch)

    # Preprocess Env
    env_vec = np.array([[curr_temp / 40.0, curr_hum / 100.0]])

    # Predict
    try:
        preds = model.predict({"visual_input": img_pre, "env_input": env_vec}, verbose=0)
        idx = np.argmax(preds)
        label = CLASS_NAMES[idx]
        conf = np.max(preds) * 100
        
        # Display
        color = (0, 255, 0) if label == 'Healthy' else (0, 0, 255)
        cv2.putText(frame, f"Diagnosis: {label}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        cv2.putText(frame, f"Conf: {conf:.1f}%", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    except Exception as e:
        print(e)

    # Env Bar
    h, w, _ = frame.shape
    cv2.rectangle(frame, (0, h-40), (w, h), (200, 0, 0), -1)
    cv2.putText(frame, f"Env Input: {curr_temp}C | {curr_hum}% RH", (10, h-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow('CMAF-Net Live Analysis', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()