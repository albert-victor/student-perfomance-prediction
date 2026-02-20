# Data manipulation and preprocessing
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import RobustScaler  # Handles outliers/extreme values

# Model persistence
import joblib

# Deep learning framework
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Custom module for data integration
from data_integration import integrate_data

# Define simple Neural Network model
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

# Fungsi ya kutoa features na labels
def prepare_data(df):
    X = df[['gpa', 'attendance', 'exam_results', 'financial_status']].values  
    y = df['label'].values
    return X, y

# Fungsi ya train model
def train_and_save_model():
    df = integrate_data()
    X, y = prepare_data(df)
    scaler = RobustScaler() 
    X_scaled = scaler.fit_transform(X)


    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # To PyTorch tensors
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

    # DataLoader
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Model, loss, optimizer
    model = StudentNet()
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Train loop (epochs 50 ili iwe fast)
    for epoch in range(50):
        model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    # Evaluate
    model.eval()
    with torch.no_grad():
        y_pred_prob = model(X_test_tensor)
        y_pred = (y_pred_prob > 0.5).float()
        accuracy = accuracy_score(y_test, y_pred.numpy())

    print(f"Accuracy: {accuracy * 100:.2f}%")

    # Save model na scaler
    torch.save(model.state_dict(), 'model.pt')
    joblib.dump(scaler, 'scaler.pkl')

    return accuracy

if __name__ == "__main__":
    train_and_save_model()