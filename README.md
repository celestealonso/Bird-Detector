# Bird Detector

![Android](https://img.shields.io/badge/Android-Native-3DDC84?logo=android)
![Kotlin](https://img.shields.io/badge/Kotlin-100%25-7F52FF?logo=kotlin)
![TensorFlow Lite](https://img.shields.io/badge/TensorFlow_Lite-Edge_AI-FF6F00?logo=tensorflow)

## Project Overview
This project implements a complete **Edge AI (On-Device Machine Learning)** solution for Fine-Grained Visual Categorization (FGVC). It consists of a convolutional neural network (MobileNetV2) trained to classify **200 distinct bird species** and natively deployed to an Android application. 

The primary engineering achievement of this project is its **100% offline capability**. By utilizing TensorFlow Lite and optimizing the model architecture, the application performs zero-latency inference directly on the smartphone's hardware, making it ideal for remote environments (e.g., hiking trails, national parks) where cellular connectivity is unavailable.

## Key Technical Features
* **Custom Transfer Learning:** Utilizes a frozen MobileNetV2 backbone pre-trained on ImageNet, with a custom dense classification head.
* **Edge Optimization:** The final `.tflite` model weighs only **~10 MB**, solving the data-starvation and computational limits found in heavier server-side models like ResNet50.
* **Native Android Deployment:** Built entirely in Kotlin.
* **Real-Time Preprocessing:** Implements a dynamic Center Crop algorithm to preserve 1:1 image aspect ratios and utilizes bitwise operators to safely unpack 32-bit ARGB camera feeds into the discrete RGB floating-point tensors expected by the model.

---

## Model Performance & Ablation Study
To validate the architectural choice, MobileNetV2 was benchmarked against ResNet50 (25M+ parameters) under identical training constraints (200 classes). MobileNetV2 proved vastly superior for edge deployment:

| Metric | MobileNetV2 (Deployed) | ResNet50 (Baseline) |
| :--- | :--- | :--- |
| **Test Accuracy** | **59.10%** | 58.42% (Early Stopping) |
| **Test Loss** | **1.4926** | 1.5703 |
| **Model Size** | **~10 MB** | ~96 MB |
| **Computational Target** | Edge / Mobile | Cloud / Server |

---

## How to Run the Project

### Part 1: Running the Machine Learning Model (Python/Colab)
1. Navigate to the `/model_training` directory.
2. Open `bird_classification.ipynb` using Google Colab or Jupyter Notebook.
3. Download the CUB-200-2011 dataset (or your equivalent 200-class dataset) and update the `train_path` and `test_path` variables in the first cell.
4. Run all cells sequentially to train the model. The final cell will automatically export the `model.tflite` file.

### Part 2: Running the Android Application
1. Open **Android Studio**.
2. Select `File > Open` and select the `/android_app` folder from this repository.
3. Wait for Gradle to finish syncing the dependencies.
4. Connect an Android physical device via USB (recommended for camera testing) or launch an Android Emulator.
5. Click the **Run 'app'** button.

---

## Built With
* **Python 3.x** - Data science logic
* **TensorFlow & Keras** - Model training and conversion
* **Kotlin** - Android application development
* **CameraX API** - Image capture and geometric cropping
