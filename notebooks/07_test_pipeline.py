
import joblib
import pandas as pd

# Load complete ML Pipeline
pipeline = joblib.load(
    "../outputs/models/student_performance_pipeline.pkl"
)

print("Complete ML Pipeline loaded successfully!")

# Create sample student information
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

print("\nStudent Information:")
print(student_df)

# Predict final grade
prediction = pipeline.predict(student_df)

predicted_grade = prediction[0]

print("\n========== STUDENT GRADE PREDICTION ==========")
print("Predicted Final Grade:", round(predicted_grade, 2), "/ 20")
print("==============================================")
