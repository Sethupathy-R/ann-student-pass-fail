# ANN Project — Student Pass / Fail

Loofy, idhu unga ANN document base panni ready panna project.

**Enna pannum?** Study Hours + Attendance kudutha, student PASS-a FAIL-a nu ANN predict pannum.

- Input: 2 features (Study Hours, Attendance)
- Hidden layer: Dense(8, relu) — patterns learn pannum
- Output: Dense(1, sigmoid) — 0 to 1 probability
- Probability >= 0.5 na PASS, illana FAIL

## VS Code-la run panna steps

1. VS Code open pannu.
2. File > Open Folder > indha `ann-project` folder-a select pannu.
3. Terminal open pannu (Terminal > New Terminal).
4. Requirements install pannu:
   ```
   pip install -r requirements.txt
   ```
5. Main project run pannu:
   ```
   python ann_student_pass_fail.py
   ```
6. TensorFlow illana / slow-na, NumPy demo run pannu (adhe idea, TensorFlow thevai illa):
   ```
   python ann_numpy_demo.py
   ```

## Files

- `ann_student_pass_fail.py` — TensorFlow/Keras ANN (unga document code maadhiri)
- `ann_numpy_demo.py` — NumPy mattum, seekiram run aagum
- `requirements.txt` — thevaiyana libraries

Interview one line: "ANN is a Deep Learning model consisting of interconnected neurons arranged in layers that learns patterns from data."
