
import csv
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("Here we go MMU!")
print("AI FROST DETECTOR")


# 1. Convert time into numerical hours
def convert_time(t):
    hour, minute = map(int, t.strip().split(":"))
    return hour + minute / 60


# 2. Read the CSV dataset
def read_csv(filename):

    humidity = []
    temperature = []
    times = []
    frost = []

    with open(filename, mode="r", encoding="utf-8") as file:

        reader = csv.reader(file)
        next(reader, None)  # Skip header

        for line_number, columns in enumerate(reader, start=2):

            if not columns or len(columns) < 7:
                continue

            try:
                time = convert_time(columns[3])
                temp = float(columns[4])
                hum = float(columns[5])
                frost_value = float(columns[6])

                if not all(np.isfinite(v) for v in
                           [time, temp, hum, frost_value]):
                    continue

                humidity.append(hum)
                temperature.append(temp)
                times.append(time)
                frost.append(frost_value)

            except (ValueError, IndexError):
                print(f"Skipping invalid row: {line_number}")

    print(f"\nTotal observations: {len(humidity)}")

    return (
        np.array(humidity),
        np.array(temperature),
        np.array(times),
        np.array(frost)
    )


# 3. Prepare sequential training data
def prepare_data(humidity, temperature, time, frost, window=4):

    X = []
    y = []

    for i in range(window, len(humidity)):

        current_sequence = []

        for j in range(i - window, i):

            current_sequence.extend([
                humidity[j],
                temperature[j],
                time[j]
            ])

        X.append(current_sequence)
        y.append(frost[i])

    return np.array(X), np.array(y)


# 4. Load dataset
humidity, temperature, time, frost = read_csv(
    "frost_forcast.csv"
)

# Check that enough observations exist
if len(humidity) <= 4:
    raise ValueError("Not enough observations to train the model.")

# Check frost labels
if not set(np.unique(frost)).issubset({0.0, 1.0}):
    raise ValueError(
        "Frost values must be binary (0 or 1) for this classifier."
    )

# 5. Prepare training features and targets
X, y = prepare_data(
    humidity,
    temperature,
    time,
    frost,
    window=4
)

print("\nPrepared dataset shape:", X.shape)
print("Target shape:", y.shape)


# 6. Split data chronologically
split_index = int(len(X) * 0.8)

if split_index == 0 or split_index == len(X):
    raise ValueError("Not enough data for training and testing.")

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

if len(np.unique(y_train)) < 2:
    raise ValueError(
        "Training data must contain both frost classes (0 and 1)."
    )


# 7. Build the neural network
model = make_pipeline(
    StandardScaler(),

    MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        solver="adam",
        max_iter=1000,
        random_state=42,
        early_stopping=False
    )
)


# 8. Train the model
print("\nTraining AI Frost Detector...")

model.fit(X_train, y_train)

print("Training completed!")


# 9. Evaluate the model
predictions = model.predict(X_test)

print("\nMODEL PERFORMANCE")

print("Accuracy:",
      accuracy_score(y_test, predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))


# 10. Save the trained model
joblib.dump(model, "frost_detector_model.pkl")

print("\nModel saved successfully!")


# 11. Make a prediction using the latest 4 observations
latest_data = np.array([
    [
        humidity[-4], temperature[-4], time[-4],
        humidity[-3], temperature[-3], time[-3],
        humidity[-2], temperature[-2], time[-2],
        humidity[-1], temperature[-1], time[-1]
    ]
])

prediction = model.predict(latest_data)[0]

probability = model.predict_proba(latest_data)[0]

print("\nFROST FORECAST")

if prediction == 1:
    print("Frost is predicted!")
else:
    print("No frost is predicted.")

print("Frost probability:", probability[1])
