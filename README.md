# Student Graduation & Dropout Prediction System

![Main Dashboard](assets/images/demo-1-dashboard.png)
![Prediction Result](assets/images/demo-2-prediction.png)

A modern AI-powered prototype that predicts whether a student is likely to Graduate or Drop Out using distributed academic data sources.

 # Project Purpose
This project demonstrates how distributed data from multiple database nodes can be integrated and used in an intelligent prediction system for student outcomes.

# The system helps to:
- Detect dropout risk early
- Support academic intervention planning
- Apply distributed systems concepts in education analytics

 # Core Features
- Integrates student records from two SQLite databases:
  - `graduates.db`
  - `dropouts.db`
- Cleans and preprocesses data (encoding + scaling)
- Trains a neural-network model (PyTorch)
- Saves trained artifacts (`model.pt`, `scaler.pkl`)
- Provides real-time prediction through a Streamlit UI
- Displays confidence/probability for each prediction

 Tech Stack
- Language: Python
- UI: Streamlit
- ML/DL: PyTorch
- Data Processing: Pandas, NumPy
- Preprocessing & Metrics: scikit-learn
- Model Persistence: Joblib + PyTorch `state_dict`
- Databases: SQLite (distributed-node simulation)

 Architecture Overview
- Data Nodes: `graduates.db`, `dropouts.db`
- Integration Layer: `data_integration.py`
- Training Layer: `train_model.py`
- Inference Layer: `predict.py`
- Presentation Layer: `app.py`

 Why This Project Matters
- Connects distributed systems theory with practical predictive analytics
- Encourages data-driven academic decisions
- Provides an extensible base for real deployment

 # Project Structure
```text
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
|-- README.md
`-- assets/
    `-- images/
        |-- demo-1-dashboard.png
        `-- demo-2-prediction.png
```

 Setup & Run
1. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn joblib streamlit torch
   ```
2. Train model:
   ```bash
   python train_model.py
   ```
3. Run app:
   ```bash
   streamlit run app.py
   ```

 Notes
- Current data is synthetic (generated for simulation).
- For production, use real institutional data with stronger governance/security controls.

 Academic Info
- Course: Distributed Systems

---
<p align="center">
  Built with purpose for smarter student success prediction.<br>
  If this project helpful, please give it a ⭐ on GitHub, • 2026
</p>




