import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_predict

# DML - Double Machine Learning
# Estimates the causal effect of price on demand

def run_dml(df):
    # X = confounders, T = price, Y = demand
    X = df[['day', 'competitor_price']].values if 'competitor_price' in df.columns else df[['day']].values
    T = df['price'].values
    Y = df['demand'].values

    # Step 1: Predict Y from X
    model_y = RandomForestRegressor(n_estimators=100, random_state=42)
    y_hat = cross_val_predict(model_y, X, Y, cv=5)

    # Step 2: Predict T from X
    model_t = RandomForestRegressor(n_estimators=100, random_state=42)
    t_hat = cross_val_predict(model_t, X, T, cv=5)

    # Step 3: Estimate effect using residuals
    y_res = Y - y_hat
    t_res = T - t_hat

    effect = np.dot(t_res, y_res) / np.dot(t_res, t_res)
    print(f"Price Effect (DML): {effect:.4f}")
    print(f"Estimated effect: 1 unit price increase -> demand change {effect:.2f}")
    return effect

if __name__ == "__main__":
    print("DML module ready")