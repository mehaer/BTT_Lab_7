# Handwritten Digit Recognition — CNN on MNIST Dataset

## Overview
This project focuses on the **modeling phase** of the machine learning lifecycle using the **MNIST handwritten digit dataset** — one of the most famous datasets in computer vision.  
The goal is to **train a Convolutional Neural Network (CNN)** from scratch using **Keras** to accurately classify handwritten digits (0–9).  

The project demonstrates how CNNs extract spatial patterns from image data and how modern deep learning architectures perform supervised classification tasks.

---

## Objectives
In this lab, I completed the following tasks:

1. **Data Preparation**
   - Loaded and explored the **MNIST dataset** of handwritten digits  
   - Defined the **label** (digit 0–9) and **features** (pixel values)  
   - Split the dataset into **training** and **test** sets  
   - Visualized sample images to better understand the data distribution  

2. **Model Construction**
   - Designed a **Convolutional Neural Network (CNN)** architecture using Keras  
   - Built a sequential stack of layers to process and classify images  

3. **CNN Architecture**
   - **Input Layer:** takes in images shaped according to the MNIST format (28×28×1)  
   - **Hidden Layers:**  
     - **4 Convolutional Layers** with increasing filter counts (16, 32, 64, 128)  
       - Each composed of:  
         - `Conv2D()` — convolution operation  
         - `BatchNormalization()` — stabilizes learning  
         - `ReLU()` — introduces non-linearity  
     - **1 Global Average Pooling Layer** — reduces spatial dimensions before output  
   - **Output Layer:**  
     - `Dense(10)` — 10 units corresponding to the digits (0–9)  

4. **Model Training**
   - Compiled the CNN using an optimizer (e.g., Adam) and loss function (`sparse_categorical_crossentropy`)  
   - Trained the model on the training data  
   - Monitored training performance using accuracy and loss metrics  

5. **Evaluation**
   - Evaluated model performance on both **training** and **test** sets  
   - Visualized predictions and model accuracy  
   - Assessed model generalization to unseen handwritten digits  

---

## Key Concepts Practiced
- Convolutional Neural Network (CNN) Fundamentals  
- Convolution, Activation, Normalization, and Pooling Layers  
- Model Compilation, Training, and Evaluation with Keras  
- Computer Vision and Image Classification  
- Global Average Pooling for feature reduction  
- MNIST Dataset Exploration and Preprocessing  

---

## Tools & Libraries
- **Python 3.x**
- **Jupyter Notebook**
- **TensorFlow / Keras**
- **NumPy**
- **pandas**
- **matplotlib**, **seaborn**

---

## CNN Architecture Summary

| Layer Type                | Filters/Units | Kernel Size | Activation | Notes |
|----------------------------|---------------|--------------|-------------|--------|
| InputLayer                 | -             | -            | -           | 28×28×1 input shape |
| Conv2D                     | 16            | 3×3          | ReLU        | + BatchNorm |
| Conv2D                     | 32            | 3×3          | ReLU        | + BatchNorm |
| Conv2D                     | 64            | 3×3          | ReLU        | + BatchNorm |
| Conv2D                     | 128           | 3×3          | ReLU        | + BatchNorm |
| GlobalAveragePooling2D     | -             | -            | -           | Reduces features |
| Dense (Output Layer)       | 10            | -            | Softmax     | Classifies digits |

---

## Example Code Snippet

```python
from tensorflow import keras

# Create Sequential model
cnn_model = keras.Sequential()

# Input layer
cnn_model.add(keras.layers.InputLayer(input_shape=X_train.shape[1:]))

# Convolutional layers
for filters in [16, 32, 64, 128]:
    cnn_model.add(keras.layers.Conv2D(filters=filters, kernel_size=3))
    cnn_model.add(keras.layers.BatchNormalization())
    cnn_model.add(keras.layers.ReLU())

# Pooling and output
cnn_model.add(keras.layers.GlobalAveragePooling2D())
cnn_model.add(keras.layers.Dense(10, activation='softmax'))
