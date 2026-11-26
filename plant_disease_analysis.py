"""
Plant Disease Dataset - CSV/Excel cleaning, EDA and Matplotlib dashboard
Primary libraries: pandas, numpy, matplotlib, seaborn
Dataset metadata derived from the published PlantVillage 38-class label list.

Run:
    pip install pandas numpy matplotlib seaborn openpyxl
    python plant_disease_analysis.py

Optional:
    python plant_disease_analysis.py --csv plantvillage_class_metadata.csv
"""
import argparse
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def load_data(csv_file, excel_file):
    # Read CSV file
    csv_df = pd.read_csv(csv_file)
    # Read Excel file
    excel_df = pd.read_excel(excel_file, sheet_name="Class_Metadata")
    print("\\nCSV imported successfully:", csv_df.shape)
    print("Excel imported successfully:", excel_df.shape)
    return csv_df

def inspect_data(df):
    print("\n--- FIRST FIVE ROWS ---")
    print(df.head())
    print("\n--- DATASET SHAPE ---")
    print(df.shape)
    print("\n--- DATA TYPES / INFO ---")
    print(df.info())
    print("\n--- STATISTICAL SUMMARY ---")
    print(df.describe(include="all"))
    print("\n--- MISSING VALUES ---")
    print(df.isnull().sum())
    print("\n--- DUPLICATE ROWS ---")
    print(df.duplicated().sum())

def clean_data(df):
    data = df.copy()
    data.columns = [re.sub(r"[^a-z0-9_]+", "_", c.strip().lower()).strip("_")
                    for c in data.columns]
    for col in ["class_label", "crop", "condition", "status"]:
        if col in data.columns:
            data[col] = data[col].astype("string").str.strip()
    data = data.drop_duplicates()
    data = data.dropna(subset=["class_label", "crop", "condition", "status"])
    data["is_healthy"] = data["status"].str.lower().eq("healthy")
    return data

def analyze_data(df):
    print("\n--- CROP-WISE CLASS COUNTS ---")
    print(df["crop"].value_counts())
    print("\n--- HEALTHY / DISEASED CLASS COUNTS ---")
    print(df["status"].value_counts())
    print("\\nTotal classes:", len(df))
    print("Unique crops:", df["crop"].nunique())
    print("Disease classes:", (df["status"] == "Diseased").sum())
    print("Healthy classes:", (df["status"] == "Healthy").sum())

def create_dashboard(df, output_file="plant_disease_dashboard.png"):
    sns.set_theme(style="whitegrid")
    crop_counts = df.groupby("crop").size().sort_values()
    status_counts = df["status"].value_counts().reindex(["Diseased", "Healthy"]).fillna(0)
    fig = plt.figure(figsize=(16, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 2.2])
    fig.suptitle("PLANT DISEASE DATA ANALYTICS DASHBOARD",
                 fontsize=21, fontweight="bold")
    ax0 = fig.add_subplot(gs[0, :])
    ax0.axis("off")
    kpis = [(len(df), "Plant-condition classes"),
            (df["crop"].nunique(), "Crop types"),
            (int((df["status"] == "Diseased").sum()), "Disease classes"),
            (int((df["status"] == "Healthy").sum()), "Healthy classes")]
    for i, (value, label) in enumerate(kpis):
        x = 0.06 + i * 0.24
        ax0.text(x, 0.60, str(value), fontsize=28, fontweight="bold",
                 ha="center", transform=ax0.transAxes)
        ax0.text(x, 0.22, label, fontsize=12, ha="center",
                 transform=ax0.transAxes)
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.barh(crop_counts.index, crop_counts.values)
    ax1.set_title("Number of classes by crop", fontweight="bold")
    ax1.set_xlabel("Class count")
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.bar(status_counts.index, status_counts.values)
    ax2.set_title("Healthy vs diseased class types", fontweight="bold")
    ax2.set_ylabel("Number of classes")
    for i, value in enumerate(status_counts.values):
        ax2.text(i, value + 0.3, str(int(value)), ha="center")
    fig.text(0.5, 0.01,
             "Counts refer to class labels, not individual image frequencies.",
             ha="center", fontsize=9)
    fig.savefig(output_file, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Dashboard saved:", output_file)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="plantvillage_class_metadata.csv")
    parser.add_argument("--excel", default="plantvillage_class_metadata.xlsx")
    args = parser.parse_args()
    raw = load_data(args.csv, args.excel)
    inspect_data(raw)
    cleaned = clean_data(raw)
    print("\nCleaned dataset shape:", cleaned.shape)
    analyze_data(cleaned)
    cleaned.to_csv("plantvillage_cleaned.csv", index=False)
    cleaned.to_excel("plantvillage_cleaned.xlsx", index=False)
    create_dashboard(cleaned)
    print("\nSaved cleaned CSV, Excel and dashboard.")

if __name__ == "__main__":
    main()
