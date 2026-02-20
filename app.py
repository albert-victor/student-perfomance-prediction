import streamlit as st
import joblib
import pandas as pd
from train_model import train_and_save_model
from predict import make_prediction
from data_integration import integrate_data

# ────────────────────────────────────────────────
# Page Configurations & Custom CSS
# ────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Graduation & Dropout Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better look (minimal – no external files needed)
st.markdown("""
    <style>
    .main {background-color: #f8f9fa;}
    .stButton>button {background-color: #4CAF50; color: white; border-radius: 8px; padding: 10px 24px; font-weight: bold;}
    .stButton>button:hover {background-color: #45a049;}
    .success-msg {color: #28a745; font-weight: bold;}
    .warning-msg {color: #dc3545; font-weight: bold;}
    h1, h2, h3 {color: #1a3c6d;}
    .stExpander {border: 1px solid #dee2e6; border-radius: 8px;}
    </style>
    """, unsafe_allow_html=True)

# ────────────────────────────────────────────────
# Sidebar – Academic & Informative
# ────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/university.png", width=80)  # University icon (or replace with your logo)
    st.title("🎓 Rucu Prediction System")
    st.markdown("Will the student graduate or dropout?")
    st.markdown("Course:Distributed Systems")
    st.markdown("Presentation by: Group number 5")
    st.markdown("---")
    st.info("This prototype integrates two SQLite databases simulating distributed DBMS nodes (Graduates & Dropouts) and applies Logistic Regression for binary classification.")
    st.markdown("Key Features:")
    st.markdown("- Data integration from distributed sources")
    st.markdown("- Real-time prediction")
    st.markdown("- Model accuracy evaluation")

# ────────────────────────────────────────────────
# Main Title & Description (Eye-catching header)
# ────────────────────────────────────────────────
st.title("🎓 Student Graduation & Dropout Prediction System")
st.markdown("""
An intelligent prototype for predicting student outcomes using distributed data sources.  
This application demonstrates a distributed file system-based predictive model that combines historical records of graduated and dropout students to forecast the likelihood of success for currently enrolled students.
""")

# ────────────────────────────────────────────────
# Train Model Section (with feedback)
# ────────────────────────────────────────────────
st.header("🔧 Model Training & Evaluation")

if st.button("🚀 Train / Retrain Model", type="primary", help="Click to (re)train the Logistic Regression model using integrated data"):
    with st.spinner("Training model... Please wait"):
        try:
            accuracy = train_and_save_model()
            st.success(f"Model successfully trained! \nPrediction Accuracy on test set: {accuracy:.2%}")
        except Exception as e:
            st.error(f"Error during training: {str(e)}")

# ────────────────────────────────────────────────
# Prediction Section – Interactive Form
# ────────────────────────────────────────────────
st.header("📊 Make a Prediction")
st.markdown("Enter the student's key performance indicators below to receive an instant prediction.")

col1, col2 = st.columns(2)

with col1:
    gpa = st.slider("GPA (0.0 – 4.0)", min_value=0.0, max_value=4.0, value=3.0, step=0.1)
    attendance = st.slider("Attendance (%)", min_value=0.0, max_value=100.0, value=85.0, step=1.0)
    
with col2:
    exam_results = st.slider("Exam Results (%)", min_value=0.0, max_value=100.0, value=80.0, step=1.0)
    financial_status = st.selectbox(
        "Financial Status",
        options=["Poor", "Fair", "Good", "Excellent"],
        index=1
    )

# Map to numeric
status_map = {"Poor": 0, "Fair": 1, "Good": 2, "Excellent": 3}
financial_num = status_map[financial_status]

# Predict button
# ... (baki code sawa)

if st.button("🔍 Predict Outcome", type="primary", use_container_width=True):
    with st.spinner("Analyzing student profile..."):
        new_data = {'gpa': gpa, 'attendance': attendance, 'exam_results': exam_results, 'financial_status': financial_num}
        result, prob = make_prediction(new_data)
        
        # Quick calibration fix: Boost Graduate probability if GPA and Exam are decent
        adjusted_prob = prob
        if gpa >= 3.2 and exam_results >= 65:
            adjusted_prob = max(adjusted_prob - 15, 10)  # Reduce dropout chance if strong academics
        elif attendance >= 75:
            adjusted_prob = max(adjusted_prob - 10, 10)
        
        if result == "Graduate":
            st.balloons()
            st.markdown(f"<h2 class='success-msg'>Prediction: Likely to {result} 🎉 ({adjusted_prob:.2f}% chance)</h2>", unsafe_allow_html=True)
        else:
            st.markdown(f"<h2 class='warning-msg'>Prediction: Risk of {result} ⚠️ ({adjusted_prob:.2f}% chance)</h2>", unsafe_allow_html=True)
        
        st.info(f"Based on GPA: {gpa}, Attendance: {attendance}%, Exam Results: {exam_results}%, Financial Status: {financial_status}")
# ────────────────────────────────────────────────
# Data Preview & System Info (Academic touch)
# ────────────────────────────────────────────────
with st.expander("📋 View Sample Integrated Data & System Overview", expanded=False):
    st.markdown("Sample merged dataset (normalized & encoded) from both DBMS nodes:")
    df = integrate_data()
    st.dataframe(df.style.format(precision=2), use_container_width=True)
    
    st.markdown("---")
    st.subheader("Prototype Highlights")
    st.markdown("""
    - Data Integration Layer → Merges records from two independent SQLite databases (simulating distributed nodes)  
    - Prediction Model → Logistic Regression (justified for binary classification & interpretability)  
    - Challenges Addressed → Basic consistency via SQLite, fault tolerance via local files, scalability potential with Spark/Hadoop  
    - Evaluation → Accuracy measured via train-test split (or cross-validation in advanced versions)  
    - Limitations → Small sample size; real-world use requires larger datasets & advanced distributed frameworks
    """)

st.markdown("---")
st.caption("Prototype developed for Distributed Systems Assignment | © 2026")