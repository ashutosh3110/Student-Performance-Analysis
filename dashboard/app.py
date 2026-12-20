
import streamlit as st
import pandas as pd
import joblib
import os


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)


# ==========================================
# 2. LOAD MACHINE LEARNING PIPELINE
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
# Initialize prediction history
if "prediction_history" not in st.session_state:    
                st.session_state.prediction_history = []

MODEL_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "models",
    "student_performance_pipeline.pkl"
)

pipeline = joblib.load(MODEL_PATH)


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🎓 Student Analytics")

st.sidebar.write("Student Performance Prediction")

st.sidebar.divider()

st.sidebar.subheader("Project Information")

st.sidebar.write("**Algorithm:** Random Forest")
st.sidebar.write("**Task:** Regression")
st.sidebar.write("**Dataset:** Student Mathematics")

st.sidebar.divider()

st.sidebar.subheader("Model Evaluation")

st.sidebar.metric("Test MAE", "3.00")
st.sidebar.metric("Test R²", "0.295")

st.sidebar.info(
    "The model estimates final student grades "
    "using 30 input features."
)

# ==========================================
# 3. DASHBOARD INTRODUCTION
# ==========================================

st.title("🎓 Student Performance Prediction System")

st.write(
    """
    Welcome to the Student Performance Prediction System.

    This application uses Machine Learning to predict
    a student's final mathematics grade based on
    demographic, family, academic and lifestyle information.
    """
)

st.divider()

st.subheader("About This Project")

st.write(
    """
    - Machine Learning Algorithm: Random Forest Regressor
    - Prediction Type: Regression
    - Target Variable: G3 (Final Grade)
    - Grade Range: 0 to 20
    - Dataset: Student Mathematics Performance
    """
)


# ==========================================
# 4. STUDENT INFORMATION FORM
# ==========================================

st.divider()

st.header("Student Information")

st.write(
    "Enter the student's information below to predict the final grade."
)

with st.form("student_prediction_form"):

    # PERSONAL INFORMATION

    st.subheader("1. Personal Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        school = st.selectbox("School", ["GP", "MS"])
        sex = st.selectbox("Gender", ["F", "M"])
        age = st.number_input("Age", 15, 22, 17)

    with col2:
        address = st.selectbox("Address", ["U", "R"])
        famsize = st.selectbox("Family Size", ["GT3", "LE3"])
        Pstatus = st.selectbox("Parent Cohabitation Status", ["T", "A"])

    with col3:
        Medu = st.selectbox("Mother's Education", [0, 1, 2, 3, 4])
        Fedu = st.selectbox("Father's Education", [0, 1, 2, 3, 4])


    # FAMILY INFORMATION

    st.subheader("2. Family Information")

    col1, col2 = st.columns(2)

    with col1:
        Mjob = st.selectbox(
            "Mother's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )

        Fjob = st.selectbox(
            "Father's Job",
            ["teacher", "health", "services", "at_home", "other"]
        )

        guardian = st.selectbox(
            "Guardian",
            ["mother", "father", "other"]
        )

    with col2:
        famrel = st.slider("Family Relationship", 1, 5, 4)

        famsup = st.selectbox(
            "Family Educational Support", ["yes", "no"]
        )

        schoolsup = st.selectbox(
            "School Educational Support", ["yes", "no"]
        )


    # ACADEMIC INFORMATION

    st.subheader("3. Academic Information")

    col1, col2 = st.columns(2)

    with col1:
        reason = st.selectbox(
            "Reason for Choosing School",
            ["home", "reputation", "course", "other"]
        )

        traveltime = st.selectbox(
            "Travel Time", [1, 2, 3, 4]
        )

        studytime = st.selectbox(
            "Weekly Study Time", [1, 2, 3, 4]
        )

        failures = st.selectbox(
            "Previous Class Failures", [0, 1, 2, 3]
        )

    with col2:
        paid = st.selectbox("Extra Paid Classes", ["yes", "no"])

        activities = st.selectbox(
            "Extracurricular Activities", ["yes", "no"]
        )

        nursery = st.selectbox(
            "Attended Nursery School", ["yes", "no"]
        )

        higher = st.selectbox(
            "Wants Higher Education", ["yes", "no"]
        )


    # LIFESTYLE INFORMATION

    st.subheader("4. Lifestyle Information")

    col1, col2 = st.columns(2)

    with col1:
        internet = st.selectbox("Internet Access", ["yes", "no"])

        romantic = st.selectbox(
            "In a Romantic Relationship", ["yes", "no"]
        )

        freetime = st.slider("Free Time", 1, 5, 3)

        goout = st.slider(
            "Going Out with Friends", 1, 5, 3
        )

    with col2:
        Dalc = st.slider(
            "Workday Alcohol Consumption", 1, 5, 1
        )

        Walc = st.slider(
            "Weekend Alcohol Consumption", 1, 5, 1
        )

        health = st.slider(
            "Current Health Status", 1, 5, 3
        )

        absences = st.number_input(
            "Number of School Absences", 0, 100, 0
        )


    # SUBMIT BUTTON

    submit = st.form_submit_button(
        "Predict Final Grade",
        use_container_width=True
    )


# ==========================================
# 5. PREDICTION
# ==========================================

if submit:

    student_data = {
        "school": school,
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": Pstatus,
        "Medu": Medu,
        "Fedu": Fedu,
        "Mjob": Mjob,
        "Fjob": Fjob,
        "reason": reason,
        "guardian": guardian,
        "traveltime": traveltime,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": famsup,
        "paid": paid,
        "activities": activities,
        "nursery": nursery,
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": famrel,
        "freetime": freetime,
        "goout": goout,
        "Dalc": Dalc,
        "Walc": Walc,
        "health": health,
        "absences": absences
    }

    student_df = pd.DataFrame([student_data])

    prediction = pipeline.predict(student_df)

    predicted_grade = float(prediction[0])
    if submit:

        student_data = {
        # Keep your existing 30 input features here
    }

    student_df = pd.DataFrame([student_data])

    prediction = pipeline.predict(student_df)

    predicted_grade = float(prediction[0])

    # Save prediction history
    prediction_record = {
        "Prediction Number": len(st.session_state.prediction_history) + 1,
        "Predicted Grade": round(predicted_grade, 2),
        "Age": age,
        "Study Time": studytime,
        "Previous Failures": failures,
        "Absences": absences
    }

    st.session_state.prediction_history.append(prediction_record)

    # DISPLAY PREDICTION
    st.divider()

    st.header("Student Performance Prediction")

    st.metric(
        label="Predicted Final Grade",
        value=f"{predicted_grade:.2f} / 20"
    )

    if predicted_grade >= 16:
        st.success("Excellent predicted performance!")

    elif predicted_grade >= 12:
        st.info("Good predicted performance.")

    elif predicted_grade >= 10:
        st.warning("Moderate predicted performance.")

    else:
        st.error("The model predicts a lower grade. Additional academic support may be helpful.")


    # Save prediction history

    

    # DISPLAY PREDICTION

    st.divider()

    st.header("Student Performance Prediction")

    st.metric(
        label="Predicted Final Grade",
        value=f"{predicted_grade:.2f} / 20"
    )

    st.progress(
        max(0.0, min(1.0, predicted_grade / 20))
    )

    st.info(
        """
        This is an estimated grade generated by the
        Random Forest Machine Learning model.

        Actual examination results may differ.
        """
    )

# ==========================================
# 6. MODEL PERFORMANCE
# ==========================================

st.divider()

st.header("Model Performance")

st.write(
    "The following metrics represent the performance "
    "of the trained Random Forest model on the test dataset."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Mean Absolute Error (MAE)",
        value="3.00"
    )

with col2:
    st.metric(
        label="Root Mean Squared Error (RMSE)",
        value="3.80"
    )

with col3:
    st.metric(
        label="R² Score",
        value="0.295"
    )

st.subheader("Cross-Validation Results")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        label="Average CV MAE",
        value="2.90"
    )

with col2:
    st.metric(
        label="Baseline MAE",
        value="3.65"
    )

st.info(
    """
    The Random Forest model achieved a test MAE of 3.00,
    compared with 3.65 for the baseline model.

    This represents approximately 17.72% lower MAE.
    However, individual predictions can still have
    substantial errors.
    """
)


# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "Student Performance Prediction System | "
    "Machine Learning Project"
)

# ==========================================
# 8. PREDICTION HISTORY
# ==========================================

st.divider()

st.header("Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(st.session_state.prediction_history)

    st.subheader("Prediction Trends")

    st.bar_chart(
        history_df,
        x="Prediction Number",
        y="Predicted Grade"
    )

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = history_df.to_csv(index=False)

    st.download_button(
        label="Download Prediction History",
        data=csv_data,
        file_name="student_prediction_history.csv",
        mime="text/csv"
    )

    if st.button("Clear Prediction History"):
        st.session_state.prediction_history = []
        st.rerun()

else:
    st.info("No predictions have been generated yet.")

