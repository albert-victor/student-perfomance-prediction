import sqlite3  # Moduli ya kuunganisha na SQLite databases
import pandas as pd  # Moduli ya kushughulikia data katika DataFrames
import numpy as np  # Kwa random generation

# Fungsi ya kuunda databases na kujaliza generated data (1000 records total)
def create_sample_databases():
    # Unda databases na table
    conn_grad = sqlite3.connect('graduates.db')
    cursor_grad = conn_grad.cursor()
    cursor_grad.execute('''
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY,
            gpa REAL,
            attendance REAL,
            exam_results REAL,
            financial_status TEXT,
            label INTEGER  
        )
    ''')

    # Generate realistic data kwa graduates (500 rows)
    np.random.seed(42)  # Kwa reproducibility
    num_samples = 500
    gpa_grad = np.random.normal(3.5, 0.3, num_samples).clip(3.0, 4.0)
    attendance_grad = np.random.normal(90, 5, num_samples).clip(80, 100)
    exam_grad = np.random.normal(85, 5, num_samples).clip(70, 100)
    financial_grad = np.random.choice(['Fair', 'Good', 'Excellent'], num_samples, p=[0.2, 0.5, 0.3])
    ids = list(range(1, num_samples + 1))
    sample_graduates = list(zip(ids, gpa_grad, attendance_grad, exam_grad, financial_grad, [1]*num_samples))
    cursor_grad.executemany('INSERT OR IGNORE INTO students VALUES (?, ?, ?, ?, ?, ?)', sample_graduates)
    conn_grad.commit()
    conn_grad.close()

    conn_drop = sqlite3.connect('dropouts.db')
    cursor_drop = conn_drop.cursor()
    cursor_drop.execute('''
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY,
            gpa REAL,
            attendance REAL,
            exam_results REAL,
            financial_status TEXT,
            label INTEGER  
        )
    ''')

    # Generate realistic data kwa dropouts (500 rows)
    gpa_drop = np.random.normal(2.0, 0.5, num_samples).clip(1.0, 2.8)
    attendance_drop = np.random.normal(50, 10, num_samples).clip(30, 70)
    exam_drop = np.random.normal(45, 10, num_samples).clip(20, 65)
    financial_drop = np.random.choice(['Poor', 'Fair', 'Good'], num_samples, p=[0.5, 0.3, 0.2])
    sample_dropouts = list(zip(ids, gpa_drop, attendance_drop, exam_drop, financial_drop, [0]*num_samples))
    cursor_drop.executemany('INSERT OR IGNORE INTO students VALUES (?, ?, ?, ?, ?, ?)', sample_dropouts)
    conn_drop.commit()
    conn_drop.close()

# Fungsi ya kuchukua data kutoka databases mbili na kuchanganya (preprocess bila normalization hapa – itafanywa wakati wa training)
def integrate_data():
    create_sample_databases()
    conn_grad = sqlite3.connect('graduates.db')
    df_grad = pd.read_sql_query("SELECT * FROM students", conn_grad)
    conn_grad.close()
    conn_drop = sqlite3.connect('dropouts.db')
    df_drop = pd.read_sql_query("SELECT * FROM students", conn_drop)
    conn_drop.close()
    df_combined = pd.concat([df_grad, df_drop], ignore_index=True)
    df_combined['financial_status'] = df_combined['financial_status'].map({'Poor': 0, 'Fair': 1, 'Good': 2, 'Excellent': 3})
    df_combined.fillna(0, inplace=True)
    return df_combined

if __name__ == "__main__":
    df = integrate_data()
    print(df.head())