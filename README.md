# ANN Student Pass / Fail Prediction

An Artificial Neural Network (ANN) project that predicts whether a student will pass or fail based on study hours and attendance.

## How it works

- Input: 2 features (Study Hours, Attendance)
- Hidden layer: Dense(8, activation="relu") learns patterns from the data
- Output layer: Dense(1, activation="sigmoid") gives a probability between 0 and 1
- Probability >= 0.5 means PASS, otherwise FAIL

## Tech stack

- Python
- TensorFlow / Keras
- NumPy

## How to run

Install the requirements:

```
pip install -r requirements.txt
```

Run the main TensorFlow/Keras project:

```
python ann_student_pass_fail.py
```

Or run the NumPy-only demo (same idea, no TensorFlow needed):

```
python ann_numpy_demo.py
```

## Files

- `ann_student_pass_fail.py` — TensorFlow/Keras ANN model
- `ann_numpy_demo.py` — NumPy-only demo version
- `requirements.txt` — required libraries
