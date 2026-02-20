==============================================
Student Graduation & Dropout Prediction System
==============================================
A modern AI-powered prototype that predicts whether a student is likely to Graduate or Drop Out using distributed academic data sources.

Live Theme: Education + Distributed Systems + Machine Learning

----------------------------------------------
1) Project Purpose
----------------------------------------------
This project was built to demonstrate how distributed data from multiple database nodes can be integrated and used in an intelligent prediction system for student outcomes.

The system helps:
- Detect dropout risk early
- Support academic intervention planning
- Demonstrate practical distributed-systems concepts in education analytics

----------------------------------------------
2) What The System Does (Core Functions)
----------------------------------------------
- Integrates student records from two SQLite databases:
  - `graduates.db` (students who completed)
  - `dropouts.db` (students who dropped out)
- Cleans and preprocesses data (encoding + scaling)
- Trains a neural-network model (PyTorch)
- Saves trained artifacts (`model.pt`, `scaler.pkl`)
- Provides real-time prediction through a Streamlit web interface
- Displays confidence/probability for each prediction

----------------------------------------------
3) Tech Stack
----------------------------------------------
- Language: Python
- UI: Streamlit
- ML/DL: PyTorch
- Data Processing: Pandas, NumPy
- Preprocessing + Split + Metrics: scikit-learn
- Model Persistence: Joblib + PyTorch state_dict
- Databases: SQLite (distributed-node simulation)

----------------------------------------------
4) Architecture Summary
----------------------------------------------
Data Nodes (Distributed Simulation)
- `graduates.db`
- `dropouts.db`

Integration Layer
- `data_integration.py` merges records from both nodes into one dataset.

Training Layer
- `train_model.py` prepares features, trains neural network, evaluates accuracy, saves model.

Inference Layer
- `predict.py` loads saved model + scaler and predicts outcome for new student input.

Presentation Layer
- `app.py` provides the interactive Streamlit dashboard.

----------------------------------------------
5) Why This Project Matters
----------------------------------------------
- Bridges distributed systems theory with real predictive analytics
- Supports data-driven academic decisions
- Provides a practical, extensible base for real institutional deployment

----------------------------------------------
6) Demo Screenshots (2 Required)
----------------------------------------------
Add your screenshots here after creating the images folder:

[Demo 1: Main Dashboard]
Path: `assets/images/demo-1-dashboard.png`

[Demo 2: Prediction Result]
Path: `assets/images/demo-2-prediction.png`

----------------------------------------------
7) Project Structure
----------------------------------------------
.
|-- app.py
|-- data_integration.py
|-- train_model.py
|-- predict.py
|-- graduates.db
|-- dropouts.db
|-- model.pt
|-- scaler.pkl
|-- README.txt
`-- assets/
    `-- images/
        |-- demo-1-dashboard.png
        `-- demo-2-prediction.png

----------------------------------------------
8) Setup & Run
----------------------------------------------
1. Install dependencies
   pip install pandas numpy scikit-learn joblib streamlit torch

2. Train model
   python train_model.py

3. Run app
   streamlit run app.py

----------------------------------------------
9) Notes
----------------------------------------------
- The current dataset is synthetically generated to simulate real-world patterns.
- For production use, replace synthetic data with institutional data and stronger governance/security controls.

----------------------------------------------
10) Author / Academic Info
----------------------------------------------
Course: Distributed Systems
Group: Group 5
Year: 2026

----------------------------------------------
11) GitHub Tip (Important)
----------------------------------------------
For best GitHub appearance, duplicate this file as `README.md` and keep the same content with Markdown formatting.
GitHub renders `README.md` beautifully, while `README.txt` is shown as plain text.
