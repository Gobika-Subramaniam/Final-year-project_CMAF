import cv2
import numpy as np
import tensorflow as tf
import textwrap
from tensorflow.keras.layers import Input, Dense, GlobalAveragePooling2D, Multiply, Add, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
# ==========================================
# 1. CONFIGURATION
# ==========================================
MODEL_FILENAME = 'CMAF_Net_Fixedfinal.h5' # This matches your Colab save name
CLASS_NAMES = ['Alternaria', 'Anthracnose', 'Bacterial_Blight', 'Cercospora', 'Healthy']

DISEASE_SOLUTIONS = {
    'Alternaria': "Spray Mancozeb (0.25%) or Copper Oxychloride. Use Difenoconazole for severe cases.",
    'Anthracnose': "Apply Tebuconazole + Trifloxystrobin or Azoxystrobin at 15-day intervals.",
    'Bacterial_Blight': "Prune infected parts. Spray Streptocycline (0.5g/L) + Copper Oxychloride. Sanitize field.",
    'Cercospora': "Spray Copper Oxychloride (0.25%) or Mancozeb. Monitor during 25-35C temp.",
    'Healthy': "Plant is healthy. Maintain regular irrigation and monitor nutrition."
}

# ==========================================
# 2. REBUILD ARCHITECTURE (Exact Match to Training)
# ==========================================
def build_cmaf_net():
    # We rebuild the exact structure to avoid version conflicts when loading
    IMG_SIZE = 224
    NUM_CLASSES = 5

    input_img = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="visual_input")
    base_model = MobileNetV3Large(weights=None, include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    
    x_vis = base_model(input_img)
    x_vis = GlobalAveragePooling2D()(x_vis)
    # Note: We don't need l2 regularizers during inference (prediction), only training
    x_vis = Dense(256, activation='relu')(x_vis)

    input_env = Input(shape=(2,), name="env_input")
    x_env = Dense(16, activation='relu')(input_env)
    x_env = Dense(64, activation='relu')(x_env)
    x_env = Dense(256, activation='sigmoid')(x_env)

    attention = Multiply()([x_vis, x_env])
    x_fused = Add()([x_vis, attention])

    x = Dropout(0.5)(x_fused) # Matches your training code
    x = Dense(128, activation='relu')(x)
    output = Dense(NUM_CLASSES, activation='softmax', name="classification")(x)

    return Model(inputs=[input_img, input_env], outputs=output, name="CMAF-Net")

# ==========================================
# 3. LOAD WEIGHTS
# ==========================================
print("⚙️  Initializing System...")
model = build_cmaf_net()

print(f"📂 Loading Brain ({MODEL_FILENAME})...")
try:
    # Load weights safely
    model.load_weights(MODEL_FILENAME, by_name=True, skip_mismatch=True)
    print("✅ Model Active and Ready!")
except Exception as e:
    print(f"❌ Error: {e}")
    print(f"Make sure '{MODEL_FILENAME}' is in the same folder as this script.")
    exit()

# ==========================================
# 4. DASHBOARD UI FUNCTION
# ==========================================
def draw_dashboard(frame, label, conf, solution, temp, hum):
    target_w = 800
    h, w, _ = frame.shape
    scale = target_w / w
    new_h = int(h * scale)
    frame_resized = cv2.resize(frame, (target_w, new_h))
    
    # Create Panel
    panel_h = 200
    panel = np.zeros((panel_h, target_w, 3), dtype=np.uint8)
    
    # Colors
    color = (0, 255, 0) if label == 'Healthy' else (0, 0, 255) # Green/Red
    
    # Info Column (Left)
    cv2.putText(panel, f"DIAGNOSIS:", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    cv2.putText(panel, f"{label}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    
    cv2.putText(panel, f"CONFIDENCE: {conf:.1f}%", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(panel, f"SENSORS: {temp}C | {hum}% RH", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

    # Solution Column (Right)
    cv2.line(panel, (300, 10), (300, 190), (100, 100, 100), 1) # Divider
    cv2.putText(panel, "RECOMMENDED ACTION:", (320, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    
    # Text Wrapping
    wrapper = textwrap.TextWrapper(width=45) 
    word_list = wrapper.wrap(text=solution)
    y_start = 70
    for line in word_list:
        cv2.putText(panel, line, (320, y_start), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y_start += 25

    return np.vstack((frame_resized, panel))

# ==========================================
# 5. RUN LIVE
# ==========================================
def nothing(x): pass
cv2.namedWindow('CMAF-Net System')
cv2.createTrackbar('Temp', 'CMAF-Net System', 30, 50, nothing)
cv2.createTrackbar('Humidity', 'CMAF-Net System', 65, 100, nothing)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break
    
    # Inputs
    t = cv2.getTrackbarPos('Temp', 'CMAF-Net System')
    h = cv2.getTrackbarPos('Humidity', 'CMAF-Net System')
    
    # Predict
    img_in = preprocess_input(np.expand_dims(cv2.cvtColor(cv2.resize(frame, (224,224)), cv2.COLOR_BGR2RGB), axis=0))
    env_in = np.array([[t/40.0, h/100.0]])
    
    preds = model.predict({"visual_input": img_in, "env_input": env_in}, verbose=0)
    idx = np.argmax(preds)
    label = CLASS_NAMES[idx]
    
    # Show
    ui = draw_dashboard(frame, label, np.max(preds)*100, DISEASE_SOLUTIONS[label], t, h)
    cv2.imshow('CMAF-Net System', ui)
    
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()