import pandas as pd
from dml import run_dml
df = pd.read_csv("data/processed/panel.csv")
print(run_dml(df))