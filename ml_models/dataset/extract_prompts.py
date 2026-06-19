"""
extract_prompts.py

Extract prompts from:
1. Alpaca
2. OASST1
3. Dolly 15K

Output:
unified_prompts.csv
"""

import os
import pandas as pd


DOWNLOAD_DIR = "downloads"
OUTPUT_DIR = "processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def extract_alpaca():
    filepath = os.path.join(DOWNLOAD_DIR, "alpaca.csv")

    if not os.path.exists(filepath):
        print("Alpaca dataset not found.")
        return pd.DataFrame()

    df = pd.read_csv(filepath)

    prompts = pd.DataFrame({
        "source": "alpaca",
        "prompt": df["instruction"].fillna("")
    })

    return prompts


def extract_oasst():
    filepath = os.path.join(DOWNLOAD_DIR, "oasst1.csv")

    if not os.path.exists(filepath):
        print("OASST1 dataset not found.")
        return pd.DataFrame()

    df = pd.read_csv(filepath)

    if "role" in df.columns:
        df = df[df["role"] == "prompter"]

    prompts = pd.DataFrame({
        "source": "oasst1",
        "prompt": df["text"].fillna("")
    })

    return prompts


def extract_dolly():
    filepath = os.path.join(DOWNLOAD_DIR, "dolly15k.csv")

    if not os.path.exists(filepath):
        print("Dolly dataset not found.")
        return pd.DataFrame()

    df = pd.read_csv(filepath)

    prompts = pd.DataFrame({
        "source": "dolly",
        "prompt": df["instruction"].fillna("")
    })

    return prompts


def clean_prompts(df):
    df["prompt"] = df["prompt"].astype(str)

    # Remove blanks
    df = df[df["prompt"].str.strip() != ""]

    # Remove very short prompts
    df = df[df["prompt"].str.len() > 10]

    # Remove duplicates
    df = df.drop_duplicates(subset=["prompt"])

    return df.reset_index(drop=True)


def main():
    print("=" * 60)
    print("Extracting Prompts")
    print("=" * 60)

    alpaca = extract_alpaca()
    print(f"Alpaca prompts: {len(alpaca)}")

    oasst = extract_oasst()
    print(f"OASST1 prompts: {len(oasst)}")

    dolly = extract_dolly()
    print(f"Dolly prompts: {len(dolly)}")

    combined = pd.concat(
        [alpaca, oasst, dolly],
        ignore_index=True
    )

    print(f"\nBefore cleaning: {len(combined)}")

    combined = clean_prompts(combined)

    print(f"After cleaning: {len(combined)}")

    output_file = os.path.join(
        OUTPUT_DIR,
        "unified_prompts.csv"
    )

    combined.to_csv(output_file, index=False)

    print(f"\nSaved to: {output_file}")


if __name__ == "__main__":
    main()