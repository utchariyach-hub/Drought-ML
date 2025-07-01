import pandas as pd
import joblib
import torch
import sys

from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import torch.nn as nn

class SimpleRNNModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleRNNModel, self).__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.rnn(x.unsqueeze(1))
        out = self.fc(out[:, -1, :])
        return out

class GRUModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.gru(x.unsqueeze(1))  # เพิ่ม sequence dim
        out = self.fc(out[:, -1, :])
        return out

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x.unsqueeze(1))
        out = self.fc(out[:, -1, :])
        return out



from modules.map_converter import convert_predictions

x_test_file = Path("/app/inputs/X_test.csv")
y_test_file = Path("/app/inputs/y_test.csv")
output_file = Path("/app/output/output.csv")
models_path = Path("/app/models")
log_file = Path("/app/logs/run.log")

# โหลดข้อมูล
X_test = pd.read_csv(x_test_file)
y_test = pd.read_csv(y_test_file)

predictions = []

# โหลด XGBoost model
xgb_model_path = models_path / "best_xgboost_pipeline_model.joblib"
xgb_model = joblib.load(xgb_model_path)
xgb_pred = xgb_model.predict(X_test)
predictions.append(xgb_pred)

# ฟังก์ชันโหลด PyTorch model
def load_torch_model(model_path, model_type, input_size, hidden_size=64, output_size=1):
    if model_type == "rnn":
        model = SimpleRNNModel(input_size, hidden_size, output_size)
    elif model_type == "gru":
        model = GRUModel(input_size, hidden_size, output_size)
    elif model_type == "lstm":
        model = LSTMModel(input_size, hidden_size, output_size)
    else:
        raise ValueError("Unknown model type")

    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()
    return model

# ทำนายด้วย RNN/GRU/LSTM
input_size = X_test.shape[1]

model_files = {
    "gru": "gru_best_model_r2.pth",
    "lstm": "lstm_best_model_r2.pth",
    "rnn": "rnn_best_model_r2.pth"
}

for model_type, filename in model_files.items():
    try:
        model = load_torch_model(models_path / filename, model_type, input_size)
        with torch.no_grad():
            input_tensor = torch.tensor(X_test.values, dtype=torch.float32)
            pred = model(input_tensor).numpy().flatten()
            predictions.append(pred)
    except RuntimeError as e:
        print(f"❌ Failed to load {model_type}: {e}")
        continue


# หาค่าเฉลี่ยผลทำนาย
y_pred_avg = sum(predictions) / len(predictions)

# รวมผลลัพธ์ออก output.csv
results = X_test.copy()
results["y_true"] = y_test
results["y_pred"] = y_pred_avg
results.to_csv(output_file, index=False)

# เรียกใช้ Map Converter
convert_predictions(output_file, "/app/output", log_file)
