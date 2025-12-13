
import streamlit as st
import tensorflow as tf
import cv2
import numpy as np
import os

# Image preprocessing function (should match the one used during training)
def img_preprocess(img):
    # Crop the image
    img = img[60:135, :, :]
    # Resize the image
    img = cv2.resize(img, (200, 66), interpolation=cv2.INTER_AREA)
    # Convert to YUV color space
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    # Normalize pixel values
    img = img / 255.0 - 0.5
    return img

# Load the trained model
@st.cache_resource
def load_model():
    model_path = "/content/model.h5"  
    model = tf.keras.models.load_model(model_path)
    return model

model = load_model()

st.title("Self-Driving Car Steering Angle Prediction")
st.write("Upload an image from a driving scene to predict the steering angle.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read the uploaded image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    original_img = cv2.imdecode(file_bytes, 1) # 1 means cv2.IMREAD_COLOR

    # Convert BGR to RGB for consistent processing and display
    display_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    st.image(display_img, caption='Uploaded Image', use_column_width=True)

    if st.button('Predict Steering Angle'):
        # Preprocess the image
        processed_img = img_preprocess(display_img)

        # Expand dimensions to match model input shape (batch_size, height, width, channels)
        processed_img = np.expand_dims(processed_img, axis=0)

        # Make prediction
        predicted_angle = model.predict(processed_img, verbose=0)[0][0]

        st.success(f"Predicted Steering Angle: {predicted_angle:.4f} radians")
        st.info("Positive values indicate a right turn, negative values a left turn, and values near zero indicate driving straight.")
else:
    st.write("Please upload an image to get a steering angle prediction.")
