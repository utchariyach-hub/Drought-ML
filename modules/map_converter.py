import pandas as pd
from pathlib import Path



def convert_predictions(pred_file, output_dir, log_file):
    df = pd.read_csv(pred_file)

    # ตัวอย่าง: บันทึกเป็น geojson หรือ PNG mock
    out_path = Path(output_dir) / "result.txt"
    with open(out_path, "w") as f:
        f.write("Predictions summary:\n")
        f.write(str(df.describe()))

    with open(log_file, "a") as log:
        log.write("Map conversion complete.\n")


