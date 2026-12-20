
# Student Performance Analysis and Prediction

## Project Overview

This project analyzes student academic performance and uses Machine Learning to predict students' final mathematics grades.

The project includes data cleaning, exploratory data analysis, preprocessing, model training, evaluation, and an interactive Streamlit dashboard.

## Objectives

- Analyze student academic performance.
- Identify patterns in student performance.
- Understand relationships between student characteristics and final grades.
- Build a Machine Learning regression model.
- Predict final grades using student information.
- Display predictions through an interactive dashboard.

## Dataset

Dataset: Student Performance Dataset (Mathematics)

- Total Records: 395
- Total Original Columns: 33
- Target Variable: G3 (Final Grade)
- Grade Range: 0–20

G1 and G2 were excluded because this project predicts final grades before those examination grades are available.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

## Machine Learning Models

Three regression algorithms were evaluated:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

Random Forest achieved the best test-set performance among these models.

## Model Performance

| Metric | Random Forest |
|---|---:|
| MAE | 3.00 |
| MSE | 14.45 |
| RMSE | 3.80 |
| R² Score | 0.295 |
| Cross-Validation MAE | 2.90 |

The model's test MAE is approximately 3 grade points. Predictions are estimates and can differ from actual examination results.

## Project Structure

```text
Student_Performance_Analysis/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│
├── outputs/
│   ├── charts/
│   ├── reports/
│   └── models/
│
├── dashboard/
│   └── app.py
│
├── 01_data_understanding.py
├── 02_data_quality_assesment.py
├── 03_exploratory_data_analysis.py
├── 04_data_preprocessing.py
├── 05_model_traning.py
├── 06_test_saved_model.py
├── 07_test_pipeline.py
│
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Student_Performance_Analysis
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the dashboard

```bash
streamlit run dashboard/app.py
```

## Dashboard Features

- Student information form
- Final grade prediction
- Model performance metrics
- Prediction history
- Prediction history chart
- CSV download functionality

## Limitations

- The dataset contains only 395 mathematics student records.
- Model predictions have an average absolute test error of approximately 3 grade points.
- The model does not establish causal relationships.
- Predictions should not be used as guaranteed academic outcomes.

## Future Improvements

- Improve model performance.
- Collect more student records.
- Add additional regression algorithms.
- Deploy the dashboard online.
- Add persistent prediction history using a database.

## Author

Ashutosh

Data Science and Machine Learning Project
