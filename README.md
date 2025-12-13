# Steering Angle Prediction using Deep Learning

This project presents a deep learning–based Steering Angle Prediction system designed for self-driving car applications. The model predicts a continuous steering angle value from a single front-facing road image, enabling automated lane-following behaviour.

The approach is inspired by NVIDIA’s PilotNet architecture and focuses on learning visual cues such as lane curvature, road boundaries, and overall driving context to make accurate steering decisions.

# Project Overview

Autonomous driving systems rely heavily on vision-based perception. In this project:

A Convolutional Neural Network (CNN) is trained using real driving data.

The network learns to map raw road images directly to steering angle values.

A Streamlit-based web application is used to deploy the trained model and allow users to interact with it easily.

# Model Architecture

The model follows a PilotNet-inspired CNN architecture.

It processes visual information and outputs a continuous steering angle.

The architecture is designed to capture spatial and contextual features from road images efficiently.

# Image Preprocessing Pipeline

Each input image goes through a consistent preprocessing pipeline before being passed to the model:

Cropping
Unnecessary regions (such as sky and car bonnet) are removed to focus on the road.

Resizing
Images are resized to 200 × 66, matching the input dimensions used during training.

Colour Space Conversion
RGB images are converted to YUV colour space, as used in behavioural cloning approaches.

Normalisation
Pixel values are normalised to improve training stability and prediction consistency.

This preprocessing ensures that the model receives clean and standardised inputs, leading to more reliable predictions.

#Model Saving

The trained network is saved in TensorFlow’s HDF5 (.h5) format, which allows:

Stable loading during inference

Easy integration with deployment frameworks

Compatibility across different environment

# Web Application (Deployment)

To make the model accessible, a Streamlit web application is included.

Features:

Upload any road image (.jpg, .jpeg, .png)

Get an instant steering angle prediction

Results displayed in numerical form

Simple and intuitive interface for both technical and non-technical users

This setup allows users to experiment with the model without running any training code.
