"""Run the full Week 1 pipeline:  python run_week1.py"""
import json
from src import config as C
from src.data_generator import write_raw
from src.ingest import ingest
from src.dag import identify, draw, write_assumptions
from src.split import run_split
from src.plots import baseline_plots


def main():
    print("1/5 generating raw data ...")
    truth = write_raw()
    print("2/5 ingesting + validating ...")
    df, qa = ingest()
    print("   ", json.dumps(qa))
    print("3/5 building DAG + identifying effect (DoWhy) ...")
    _, _, adjustment = identify(df)
    draw(); write_assumptions()
    print("    backdoor adjustment set:", adjustment)
    print("4/5 splitting periods + donor pool ...")
    info, naive = run_split(df)
    print(f"    donors: {info['donor_pool_size']} | benchmarks: {info['benchmarks_to_beat']}")
    print("5/5 plotting baselines ...")
    baseline_plots(df, info["donor_pool"], naive)
    print(f"\nNaive pre/post lift (BIASED): {info['naive_pre_post_lift_pct_BIASED']}%  "
          f"| True ATT: {truth['true_att_pct']}%")
    print("Week 1 complete. See reports/ and data/processed/.")


if __name__ == "__main__":
    main()
