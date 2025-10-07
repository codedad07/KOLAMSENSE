KOLAM SENSE
KOLAM SENSE is a computer vision project that classifies and analyzes traditional Indian Kolam art.

This project compares a classic machine learning model (HOG Features + XGBoost) with a modern deep learning model (ResNet50 Transfer Learning) to identify different Kolam types. Beyond classification, it also analyzes the geometric structure of the art by detecting and counting key components like dots and straight lines.

Key Features
Dual-Model Classification: Compares a traditional XGBoost classifier with a deep learning ResNet50 CNN.

Automated Data Pipeline: Includes Python scripts to scrape, clean, and process a custom image dataset from the web.

Structural Analysis: Uses OpenCV's Hough Transforms to detect and count dots and lines in classified Kolams.

Tech Stack
Python

TensorFlow & Keras

Scikit-learn & XGBoost

OpenCV & Pillow

Quickstart
Clone the repository and set up the virtual environment.

Install dependencies: pip install -r requirements.txt

Navigate into the KOLAM_CNN directory.

Run the pipeline in order:

PowerShell

# 1. Scrape data
python scrape_images.py
# 2. Clean data
python clean_and_resave_images.py
# 3. Train the model
python train_cnn.py
# 4. Analyze a new image
python analyze_kolam.py



https://youtu.be/Tmn6uTC78W8
