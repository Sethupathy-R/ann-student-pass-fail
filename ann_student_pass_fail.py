# ANN Project: Student Pass / Fail Prediction
# Based on loofy's ANN documents (9._ANN.docx + ANN_Code_Explanation.docx)
# Run in VS Code after: pip install -r requirements.txt

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Dense

np.random.seed(42)
tf.random.set_seed(42)

X = np.array([
    [1, 50],
    [2, 55],
    [2, 60],
    [3, 58],
    [3, 62],
    [4, 65],
    [4, 68],
    [5, 70],
    [5, 75],
    [6, 78],
    [6, 80],
    [7, 85],
    [7, 88],
    [8, 90],
    [8, 92],
    [9, 94],
    [9, 95],
    [10, 96],
])
y = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])

model = Sequential([
    Input(shape=(2,)),
    Dense(8, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    X,
    y,
    epochs=200,
    verbose=0
)

new_student = np.array([[7, 85]])
prediction = model.predict(new_student, verbose=0)
probability = prediction[0][0]

print("Study Hours:", new_student[0][0])
print("Attendance:", new_student[0][1])
print("Pass Probability:", round(float(probability), 2))

if probability >= 0.5:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")
