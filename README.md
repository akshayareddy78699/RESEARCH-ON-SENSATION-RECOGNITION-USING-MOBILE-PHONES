# Research on Sensation Recognition Using Mobile Phones

## Overview

This project investigates **emotion/sensation recognition** from physiological sensor data collected via mobile phones and smartwatches. Using accelerometer and gyroscope readings, we classify human emotional states into three categories:

- 😢 **Sad**
- 😐 **Neutral**
- 😊 **Happy**

Multiple machine learning and deep learning models are trained and evaluated to identify the most effective approach for real-time sensation recognition on mobile devices.

---

## Dataset

The dataset (`Dataset/acc_gyro_data.csv`) contains accelerometer and gyroscope sensor readings labeled with emotional states. It is sourced from the [Emotion Recognition Smartwatch](https://github.com/juancq/emotion-recognition-smartwatch/tree/master) project.

| Feature Type | Description |
|---|---|
| Accelerometer | X, Y, Z axis readings from the device accelerometer |
| Gyroscope | X, Y, Z axis readings from the device gyroscope |
| Label | Emotional state: Sad (-1), Neutral (0), Happy (1) |

**Class Distribution:**

The dataset contains samples across the three emotion classes (Sad, Neutral, Happy), which are visualized in the notebook.

---

## Methodology

### Preprocessing
1. **Loading**: Raw sensor data is loaded from CSV
2. **Shuffling**: Data is randomly shuffled to prevent ordering bias
3. **Normalization**: Features are normalized using `MinMaxScaler` to the range [0, 1]
4. **Train/Test Split**: 80% training, 20% testing

### Models Implemented

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| SVM (Support Vector Machine) | ~71.5% | ~71.1% | ~70.3% | ~69.3% |
| J48 (Decision Tree) | ~71.5% | ~69.7% | ~71.2% | ~69.8% |
| Random Forest | ~77.4% | ~75.0% | ~75.4% | ~75.2% |
| **CNN (Convolutional Neural Network)** | **~98.2%** | **~98.5%** | **~97.0%** | **~97.7%** |

> 🏆 The **CNN model** significantly outperforms all traditional ML methods, achieving **~98.2% accuracy**.

### CNN Architecture
- **Conv2D** (32 filters, 1×1) → ReLU → **MaxPooling2D** (1×1)
- **Conv2D** (32 filters, 1×1) → ReLU → **MaxPooling2D** (1×1)
- **Flatten** → **Dense** (256, ReLU) → **Dense** (3, Softmax)
- **Optimizer**: Adam
- **Loss**: Categorical Crossentropy
- Trained for **50 epochs** with `ModelCheckpoint` callback

---

## Project Structure

```
├── Dataset/
│   ├── acc_gyro_data.csv          # Main dataset (accelerometer + gyroscope)
│   └── testData.csv               # Test data
├── model/
│   ├── cnn_weights.hdf5           # Trained CNN model weights
│   └── cnn_history.pckl           # CNN training history
├── SensationRecognition.ipynb     # Main Jupyter Notebook (code + results)
├── SensationRecognition.html      # HTML export of the notebook
├── DatasetLink.txt                # Link to the original dataset source
├── requirements.txt               # Python dependencies
├── run.bat                        # Script to launch Jupyter Notebook
└── README.md                      # This file
```

---

## Getting Started

### Prerequisites
- Python 3.7
- pip

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/akshayareddy78699/RESEARCH-ON-SENSATION-RECOGNITION-USING-MOBILE-PHONES.git
   cd RESEARCH-ON-SENSATION-RECOGNITION-USING-MOBILE-PHONES
   ```

2. **Install dependencies**:
   ```bash
   pip install numpy==1.20.3
   pip install pandas==1.3.5
   pip install matplotlib==3.1.1
   pip install Keras==2.3.1
   pip install tensorflow==1.14.0
   pip install h5py==2.10.0
   pip install protobuf==3.16.0
   pip install jupyter==1.0.0
   pip install scikit-learn==0.22.2.post1
   pip install seaborn==0.10.1
   ```

3. **Run the notebook**:
   ```bash
   jupyter notebook
   ```
   Then open `SensationRecognition.ipynb` in your browser.

---

## Results Visualization

The notebook includes:
- **Class distribution** bar charts
- **Confusion matrices** (heatmaps) for each model
- **Comparative performance** bar graphs across all models for Accuracy, Precision, Recall, and F-Measure

---

## Technologies Used

- **Python 3.7**
- **TensorFlow / Keras** – Deep learning framework for CNN
- **scikit-learn** – SVM, Decision Tree, Random Forest classifiers
- **NumPy / Pandas** – Data manipulation
- **Matplotlib / Seaborn** – Visualization
- **Jupyter Notebook** – Interactive development environment

---

## References

- Dataset: [Emotion Recognition Smartwatch](https://github.com/juancq/emotion-recognition-smartwatch/tree/master)
