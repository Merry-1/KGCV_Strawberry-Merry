# -*- coding: utf-8 -*-
"""
Lightweight preview without pretrained models (.pth) or Zenodo images.
Uses only CSV files under datasets/measurements/ (included in the code repo).
Run: python KGCV_explore_measurements.py
"""
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

import KGCV_util as util

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results", exist_ok=True)


def main():
    for year, fname in [("2022", "weather_daily_2022.csv"), ("2023", "weather_daily_2023.csv")]:
        path = os.path.join("datasets", "measurements", fname)
        if not os.path.isfile(path):
            print(f"Missing file: {path}", file=sys.stderr)
            continue
        w = pd.read_csv(path)
        gdd, gdd_cum = util.GDDcal(Tmean=w["Tmean"].values.copy(), Tbase=3, Tup=40)
        w = w.copy()
        w["GDD_daily"] = gdd
        w["GDD_cum"] = gdd_cum

        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axes[0].plot(w["Tmean"].values, label="Tmean")
        axes[0].set_ylabel("Tmean (°C)")
        axes[0].legend(loc="upper right")
        axes[0].set_title(f"Greenhouse weather ({year})")

        axes[1].plot(w["GDD_cum"].values, color="C1", label="Cumulative GDD")
        axes[1].set_ylabel("GDD (cum.)")
        axes[1].set_xlabel("Day index (CSV row)")
        axes[1].legend(loc="lower right")

        fig.tight_layout()
        out = os.path.join("results", f"weather_preview_{year}.png")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"Saved {out}")

    print("Done. No .pth models required.")


if __name__ == "__main__":
    main()
