# AI Frost Detector

An Artificial Intelligence and Machine Learning project that uses environmental data to predict the occurrence of frost based on historical weather observations.

##  Project Overview

The AI Frost Detector uses historical temperature, humidity and time data to identify patterns associated with frost formation.

The project implements a neural network using a Multi-Layer Perceptron (MLP) classifier to predict whether frost will occur based on the previous four weather observations.

The main goal is to explore how Artificial Intelligence can be applied in weather monitoring and frost prediction, potentially helping support agricultural decision-making.

## 🎯 Objectives

- Analyse historical weather data.
- Preprocess and normalise environmental variables.
- Identify patterns in temperature, humidity and time.
- Develop a neural network for frost prediction.
- Evaluate the model's predictive performance.
- Explore the possibility of integrating the model with IoT hardware for real-time frost monitoring.

##  Technologies Used

- **Python** – Main programming language.
- **NumPy** – Numerical operations and data manipulation.
- **Scikit-learn** – Machine learning and neural network implementation.
- **Joblib** – Saving and loading the trained model.
- **CSV** – Dataset storage.

## 📂 Project Structure

```text
AI-Frost-Detector/
│
├── main.py
├── frost_forcast.csv
├── frost_detector_model.pkl
├── requirements.txt
└── README.md
```

## 📊 Dataset

The project uses a CSV dataset containing environmental observations.

The dataset includes:

| Feature | Description |
|---|---|
| Time | Time of observation |
| Temperature | Recorded environmental temperature |
| Humidity | Recorded environmental humidity |
| Frost | Frost occurrence label (0 or 1) |

The dataset is read and processed using Python before being supplied to the machine learning model.

##  Machine Learning Approach

The project follows these steps:

1. **Data Collection:** Load historical weather observations from a CSV file.
2. **Data Preprocessing:** Extract temperature, humidity, time and frost values.
3. **Feature Engineering:** Convert time into numerical values and organise observations into sequences.
4. **Data Preparation:** Use four previous observations as input features for predicting the next frost condition.
5. **Data Splitting:** Divide the dataset chronologically into 80% training data and 20% testing data.
6. **Model Development:** Implement a Multi-Layer Perceptron (MLP) neural network.
7. **Model Training:** Train the neural network using the prepared environmental data.
8. **Model Evaluation:** Assess performance using accuracy, classification reports and a confusion matrix.
9. **Prediction:** Use the trained model to predict frost occurrence.
10. **Model Saving:** Save the trained model using Joblib for future use.

##  Model Architecture

The project uses an MLP Classifier with:

- Input layer: 12 features (4 observations × 3 environmental features).
- First hidden layer: 16 neurons.
- Second hidden layer: 8 neurons.
- Activation function: ReLU.
- Optimisation algorithm: Adam.
- Output: Binary frost classification (0 or 1).

After execution, the program trains the model, evaluates its performance, displays a frost prediction and saves the trained model.

## Future Improvements

- Integrate the model with an ESP32 microcontroller.
- Connect temperature and humidity sensors for real-time environmental monitoring.
- Develop an automated frost alert system.
- Create a dashboard for visualising environmental readings and predictions.
- Explore deploying the trained model on edge devices.
- Improve prediction performance using larger and more diverse datasets.

## Project Vision

The long-term vision is to develop an intelligent frost monitoring system that combines Artificial Intelligence and Internet of Things (IoT) technologies to support timely frost detection and agricultural monitoring.

##  Author

Developed as an AI/ML and IoT learning project.

**AI Frost Detector – Bringing Intelligence to Environmental Monitoring.**
