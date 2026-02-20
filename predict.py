# Model persistence
import joblib

# Data manipulation
import pandas as pd

# Deep learning framework
import torch
import torch.nn as nn

# Redefine model class (lazima ili kuload)
class StudentNet(nn.Module):
    def __init__(self):
        super(StudentNet, self).__init__()
        self.fc1 = nn.Linear(4, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3 = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))
        return x

# Fungsi ya kufanya prediction (sasa na probability)
def make_prediction(new_data):
    model = StudentNet()
    model.load_state_dict(torch.load('model.pt'))
    model.eval()
    scaler = joblib.load('scaler.pkl')
    df_new = pd.DataFrame([new_data], columns=['gpa', 'attendance', 'exam_results', 'financial_status'])
    df_new_scaled = scaler.transform(df_new)
    input_tensor = torch.tensor(df_new_scaled, dtype=torch.float32)
    with torch.no_grad():
        prob = model(input_tensor).item()
    result = "Graduate" if prob > 0.5 else "Dropout"
    return result, round(prob * 100, 2) if result == "Graduate" else round((1 - prob) * 100, 2)

if __name__ == "__main__":
    sample = {'gpa': 0.0, 'attendance': 0.0, 'exam_results': 3.0, 'financial_status': 0}
    result, prob = make_prediction(sample)
    print(f"Prediction: {result} ({prob}% chance)")