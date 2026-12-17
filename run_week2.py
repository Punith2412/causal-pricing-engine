import glob
import pandas as pd
from src.synthetic_control import run_synthetic_control

files = glob.glob("data/processed/*.csv")
print("Found:", files)
df = pd.read_csv(files[0])
print(df.head())
print("Columns:", df.columns.tolist())

print("\nTrying Synthetic Control...")
result = run_synthetic_control()
print(result)
from src.dml import run_dml
print("\nTrying DML...")
print(run_dml(pd.read_csv("data/processed/panel.csv")))