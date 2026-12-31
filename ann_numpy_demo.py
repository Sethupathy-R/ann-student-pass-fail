# ANN demo using only NumPy (runs without TensorFlow)
# Same idea: Study Hours + Attendance -> Pass / Fail

import numpy as np

np.random.seed(42)

X = np.array([
    [1, 50], [2, 55], [2, 60], [3, 58], [3, 62], [4, 65],
    [4, 68], [5, 70], [5, 75], [6, 78], [6, 80], [7, 85],
    [7, 88], [8, 90], [8, 92], [9, 94], [9, 95], [10, 96],
], dtype=float)
y = np.array([[0], [0], [0], [0], [0], [0], [0], [1], [1],
              [1], [1], [1], [1], [1], [1], [1], [1], [1]], dtype=float)

X_scaled = X / np.array([10.0, 100.0])

W1 = np.random.randn(2, 8) * 0.5
b1 = np.zeros((1, 8))
W2 = np.random.randn(8, 1) * 0.5
b2 = np.zeros((1, 1))

for epoch in range(2000):
    hidden = np.maximum(0, X_scaled @ W1 + b1)
    output = 1 / (1 + np.exp(-(hidden @ W2 + b2)))
    error = output - y
    d_output = error * output * (1 - output)
    d_hidden = (d_output @ W2.T) * (hidden > 0)
    W2 -= 0.5 * (hidden.T @ d_output) / len(X)
    b2 -= 0.5 * d_output.mean(axis=0, keepdims=True)
    W1 -= 0.5 * (X_scaled.T @ d_hidden) / len(X)
    b1 -= 0.5 * d_hidden.mean(axis=0, keepdims=True)

new_student = np.array([[7, 85]], dtype=float)
new_scaled = new_student / np.array([10.0, 100.0])
hidden = np.maximum(0, new_scaled @ W1 + b1)
probability = float((1 / (1 + np.exp(-(hidden @ W2 + b2))))[0][0])

print("Study Hours: 7")
print("Attendance: 85")
print("Pass Probability:", round(probability, 2))
print("Prediction: PASS" if probability >= 0.5 else "Prediction: FAIL")
