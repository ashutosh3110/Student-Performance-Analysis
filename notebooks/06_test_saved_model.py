import joblib
import pandas as pd

# Load trained model
model = joblib.load(
    "../outputs/models/random_forest_model.pkl"
)

# Load preprocessor
preprocessor = joblib.load(
    "../outputs/models/preprocessor.pkl"
)

print("Model loaded successfully!")
print("Preprocessor loaded successfully!")

# ================= NEW STUDENT DATA =================

student = {
    "school": "GP",
    "sex": "M",
    "age": 17,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": 3,
    "Fedu": 2,
    "Mjob": "services",
    "Fjob": "other",
    "reason": "course",
    "guardian": "mother",
    "traveltime": 1,
    "studytime": 3,
    "failures": 0,
    "schoolsup": "no",
    "famsup": "yes",
    "paid": "no",
    "activities": "yes",
    "nursery": "yes",
    "higher": "yes",
    "internet": "yes",
    "romantic": "no",
    "famrel": 4,
    "freetime": 3,
    "goout": 2,
    "Dalc": 1,
    "Walc": 2,
    "health": 4,
    "absences": 2
}

# Convert dictionary into DataFrame
student_df = pd.DataFrame([student])

print("\nNew Student Information:")
print(student_df)

# ================= TRANSFORM STUDENT DATA =================

student_processed = preprocessor.transform(student_df)

print("\nOriginal Student Data Shape:")
print(student_df.shape)

print("\nProcessed Student Data Shape:")
print(student_processed.shape)
print(student_df)
# ================= TRANSFORM STUDENT DATA =================

student_processed = preprocessor.transform(student_df)

print("\nOriginal Student Data Shape:")
print(student_df.shape)

print("\nProcessed Student Data Shape:")
print(student_processed.shape)

# ================= FINAL GRADE PREDICTION =================

prediction = model.predict(student_processed)

predicted_grade = prediction[0]

print("\n========== STUDENT GRADE PREDICTION ==========")

print("Predicted Final Grade:", round(predicted_grade, 2), "/ 20")

print("==============================================")