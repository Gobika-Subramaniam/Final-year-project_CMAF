import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Dense, Dropout,
    GlobalAveragePooling2D, Multiply, Add
)
from tensorflow.keras.models import Model
from tensorflow.keras.applications import MobileNetV3Large


def build_cmaf_net():
    IMG_SIZE = 224
    NUM_CLASSES = 5

    # Image input
    visual_input = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="visual_input")
    base_model = MobileNetV3Large(
        include_top=False,
        weights=None,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    x_vis = base_model(visual_input)
    x_vis = GlobalAveragePooling2D()(x_vis)
    x_vis = Dense(256, activation="relu")(x_vis)

    # Sensor input (Temperature, Humidity)
    env_input = Input(shape=(2,), name="env_input")
    x_env = Dense(16, activation="relu")(env_input)
    x_env = Dense(64, activation="relu")(x_env)
    x_env = Dense(256, activation="sigmoid")(x_env)

    # CMAF Attention
    attention = Multiply()([x_vis, x_env])
    fused = Add()([x_vis, attention])

    x = Dropout(0.5)(fused)
    x = Dense(128, activation="relu")(x)
    output = Dense(NUM_CLASSES, activation="softmax", name="classification")(x)

    return Model(inputs=[visual_input, env_input], outputs=output)


def load_cmaf_model(weight_path):
    model = build_cmaf_net()

    model.load_weights(
        weight_path,
        by_name=True,
        skip_mismatch=True
    )

    return model