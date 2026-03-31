# # modules/xray_model.py

# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras import layers
# import numpy as np

# print("=" * 40)
# print("CUREWISE - LUNG X-RAY MODEL")
# print("=" * 40)

# # Check TensorFlow version
# print(f"TensorFlow version: {tf.__version__}")
# print(f"Keras version: {keras.__version__}")

# # Create a super simple model
# model = keras.Sequential([
#     layers.Input(shape=(150, 150, 3)),  # Input layer
#     layers.Conv2D(16, (3,3), activation='relu'),  # First conv layer
#     layers.MaxPooling2D(2,2),  # Pooling
#     layers.Conv2D(32, (3,3), activation='relu'),  # Second conv layer
#     layers.MaxPooling2D(2,2),
#     layers.Flatten(),
#     layers.Dense(64, activation='relu'),
#     layers.Dense(4, activation='softmax')  # 4 outputs: Normal, Pneumonia, COVID, TB
# ])

# print("\n✅ Model created successfully!")
# print(f"Total layers: {len(model.layers)}")
# print("\nReady for training! 🚀")