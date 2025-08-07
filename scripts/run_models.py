import datetime
import os
import pathlib
import pandas as pd
import joblib
import torch
import sys

from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import torch.nn as nn
from modules.map_converter import convert_predictions




class YieldRNNModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(YieldRNNModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # RNN forward pass
        out, _ = self.rnn(x, h0)

        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out

class YieldGRUModel(nn.Module):
    def __init__(self, input_size, num_layers, hidden_size):
        super(YieldGRUModel, self).__init__()
        hidden_size = 64
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])
        return out

class YieldLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(YieldLSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # Initialize hidden and cell states
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # LSTM forward pass
        out, _ = self.lstm(x, (h0, c0))

        # Decode the hidden state of the last time step
        out = self.fc(out[:, -1, :])
        return out

# Paths
base_path = Path(__file__).resolve().parent.parent
models_path = base_path / "models"
inputs_path = base_path / "inputs"
outputs_path = base_path / "output"
outputs_path.mkdir(exist_ok=True)

# Config
hidden_size = 256
num_layers = 2

def get_model_type(filename):
    filename = filename.lower()
    if "xgboost" in filename:
        return "xgboost"
    elif "rnn" in filename:
        return "rnn"
    elif "gru" in filename:
        return "gru"
    elif "lstm" in filename:
        return "lstm"
    else:
        return "unknown"

def load_input_data(model_type):
    if model_type == "xgboost":
        X = pd.read_csv(inputs_path / "X_test.csv")
        input_size = X.shape[1]
        return X, input_size
    else:
        X = torch.load(inputs_path / "X_test.pt")
        if len(X.shape) != 3:
            raise ValueError(f"❌ Tensor shape for DL models should be [batch, seq_len, features], got: {X.shape}")
        input_size = X.shape[2]
        return X, input_size

# ฟังก์ชันโหลด PyTorch model
def load_torch_model(model_path, model_type, input_size):
    if model_type == "rnn":
        model = YieldRNNModel(input_size, hidden_size, num_layers, output_size=1)
    elif model_type == "gru":
       
        model = YieldGRUModel(input_size=input_size, num_layers=num_layers, hidden_size=hidden_size)
    elif model_type == "lstm":
        model = YieldLSTMModel(input_size, hidden_size, num_layers, output_size=1)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()
    return model

def run():
    for model_file in models_path.iterdir():
        model_type = get_model_type(model_file.name)
        print(f"\n📦 Running model: {model_file.name} | type: {model_type}")

        try:
            X, input_size = load_input_data(model_type)

            if model_type == "xgboost":
                model = joblib.load(model_file)
                preds = model.predict(X)
                df_preds = pd.DataFrame(preds, columns=["predicted_yield"])

            elif model_type in ["rnn", "gru", "lstm"]:
                model = load_torch_model(model_file, model_type, input_size)

                with torch.no_grad():
                    preds = model(X).squeeze().cpu().numpy()

                df_preds = pd.DataFrame(preds, columns=["predicted_yield"])

            else:
                print(f"❌ Unsupported model type: {model_file.name}")
                continue
             
            print(model_file.stem)
            day,month,year = get_date()
            print( day,month,year)

            pathresult = makeDir(model_file.stem,day,month,year)
            print(pathresult)


            today = f'{year}-{month}-{day}'
            output_csv = f"{pathresult}/{model_file.stem}_predictions_{today}.csv"

            df_preds.to_csv(output_csv, index=False)
            convert_predictions(output_csv, outputs_path, outputs_path / "log.txt")

        except Exception as e:
            print(f"🔥 Error running model {model_file.name}: {e}")

def get_date():

    start_date = datetime.date.today() 
    year = start_date.year
    month = start_date.month
    day = start_date.day

    if day > 9:
        day_folder = f'{day}'
    else:
        day_folder = f'0{day}'

    if month > 9:
        month_folder = f'{month}'
    else:
         month_folder = f'0{month}'
    
    return day_folder,month_folder,year

def makeDir(type,day,month,year):
    #old path
    # path = f"/home/hii/drought/data22/model-data/drought_index/processed/{type}/{year}"

    #new path
    rootPath = "/app/output/"
    path = f"/app/output/{type}/{year}"


    if pathlib.Path(path).exists() == False:
        directory = f"{year}"
        parent_dir = f"{rootPath}{type}"
        path = os.path.join(parent_dir, directory) 
        os.makedirs(path) 

        directory = f"{month}"
        parent_dir = f"{rootPath}{type}/{year}"
        path = os.path.join(parent_dir, directory) 
        os.makedirs(path)

        directory = f"{day}"
        parent_dir = f"{rootPath}{type}/{year}/{month}"
        path = os.path.join(parent_dir, directory) 
        os.makedirs(path)  
    else:
        path = f"{rootPath}{type}/{year}/{month}"
        if pathlib.Path(path).exists() == False:
            directory = f"{month}"
            parent_dir = f"{rootPath}{type}/{year}"
            path = os.path.join(parent_dir, directory) 
            os.makedirs(path) 

            directory = f"{day}"
            parent_dir = f"{rootPath}{type}/{year}/{month}"
            path = os.path.join(parent_dir, directory) 
            os.makedirs(path) 
        else:
            path = f"{rootPath}{type}/{year}/{month}/{day}"
            if pathlib.Path(path).exists() == False:
                directory = f"{day}"
                parent_dir = f"{rootPath}{type}/{year}/{month}"
                path = os.path.join(parent_dir, directory) 
                os.makedirs(path)

    return path
if __name__ == "__main__":
    run()