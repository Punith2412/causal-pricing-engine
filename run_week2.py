import glob
import pandas as pd
from src.synthetic_control import fit_weights

files = glob.glob("data/processed/*.csv")
print("Found:", files)
df = pd.read_csv(files[0])
print(df.head())
print("Columns:", df.columns.tolist())

# Try Week 2 - Synthetic Control
try:
    # Hyderabad treated, others donors - adjust names if needed
    print("\nTrying Synthetic Control...")
    print(df.describe())
except Exception as e:
    print("Error:", e)

print("\nWeek 2 Ready!")