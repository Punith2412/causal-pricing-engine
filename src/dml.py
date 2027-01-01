import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict

# DML - Double Machine Learning
# Estimates the causal effect of price on demand

def run_dml(df):
    # X = confounders, T = price, Y = demand
    df = df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df['day_of_week'] = df['date'].dt.dayofweek
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    X = df[['day_of_week', 'is_weekend', 'marketing_spend']].values
    T = df['avg_price'].values
    Y = df['orders'].values
    # Step 1: Predict Y from X
    model_y = RandomForestRegressor(n_estimators=100, random_state=42)
    y_hat = cross_val_predict(model_y, X, Y, cv=5)

    # Step 2: Predict T from X
    model_t = RandomForestRegressor(n_estimators=100, random_state=42)
    t_hat = cross_val_predict(model_t, X, T, cv=5)

    # Step 3: Estimate effect using residuals
    y_res = Y - y_hat
    t_res = T - t_hat

    denom = float(np.dot(t_res, t_res))
    if not np.isfinite(denom) or denom <= 1e-12:
        raise ValueError("Insufficient treatment variation: DML denominator is zero or non-finite.")
    effect = float(np.dot(t_res, y_res) / denom)
    if not np.isfinite(effect):
        raise ValueError("Computed DML treatment effect is non-finite.")
    print(f"Price Effect (DML): {effect:.4f}")
    print(f"Estimated effect: 1 unit price increase -> demand change {effect:.2f}")
    return effect
