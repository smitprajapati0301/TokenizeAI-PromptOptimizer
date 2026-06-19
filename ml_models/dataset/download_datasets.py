"""
download_datasets.py

Downloads:
1. Alpaca
2. OpenAssistant OASST1
3. Databricks Dolly 15K

Saves datasets as CSV files for further processing.
"""

import os
import pandas as pd
from datasets import load_dataset


# Create output directory
OUTPUT_DIR = "downloads"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def download_alpaca():
    print("\nDownloading Alpaca Dataset...")

    dataset = load_dataset("tatsu-lab/alpaca")

    train_df = pd.DataFrame(dataset["train"])

    output_file = os.path.join(OUTPUT_DIR, "alpaca.csv")
    train_df.to_csv(output_file, index=False)

    print(f"✓ Alpaca saved to: {output_file}")
    print(f"✓ Rows: {len(train_df)}")


def download_oasst():
    print("\nDownloading OpenAssistant OASST1 Dataset...")

    dataset = load_dataset("OpenAssistant/oasst1")

    train_df = pd.DataFrame(dataset["train"])

    output_file = os.path.join(OUTPUT_DIR, "oasst1.csv")
    train_df.to_csv(output_file, index=False)

    print(f"✓ OASST1 saved to: {output_file}")
    print(f"✓ Rows: {len(train_df)}")


def download_dolly():
    print("\nDownloading Dolly 15K Dataset...")

    dataset = load_dataset("databricks/databricks-dolly-15k")

    train_df = pd.DataFrame(dataset["train"])

    output_file = os.path.join(OUTPUT_DIR, "dolly15k.csv")
    train_df.to_csv(output_file, index=False)

    print(f"✓ Dolly saved to: {output_file}")
    print(f"✓ Rows: {len(train_df)}")


def main():
    print("=" * 60)
    print("Prompt Optimizer Dataset Downloader")
    print("=" * 60)

    try:
        download_alpaca()
    except Exception as e:
        print(f"❌ Alpaca download failed: {e}")

    try:
        download_oasst()
    except Exception as e:
        print(f"❌ OASST1 download failed: {e}")

    try:
        download_dolly()
    except Exception as e:
        print(f"❌ Dolly download failed: {e}")

    print("\nAll downloads completed.")


if __name__ == "__main__":
    main()