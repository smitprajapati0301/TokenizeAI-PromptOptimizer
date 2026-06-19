"""
filter_coding_prompts.py

Purpose:
    Extract HIGH-QUALITY coding prompts only.

Input:
    processed/unified_prompts.csv

Output:
    processed/coding_prompts.csv
"""

import re
import pandas as pd
from pathlib import Path

INPUT_FILE = "processed/unified_prompts.csv"
OUTPUT_FILE = "processed/coding_prompts.csv"


# Strong coding indicators
CODING_KEYWORDS = [
    "python",
    "java",
    "javascript",
    "typescript",
    "react",
    "node.js",
    "nodejs",
    "node",
    "express",
    "mongodb",
    "mysql",
    "postgresql",
    "postgres",
    "sql",
    "database",
    "rest api",
    "api",
    "graphql",
    "frontend",
    "backend",
    "full stack",
    "fullstack",
    "html",
    "css",
    "bootstrap",
    "tailwind",
    "next.js",
    "nextjs",
    "vue",
    "angular",
    "django",
    "flask",
    "fastapi",
    "spring boot",
    "spring",
    "docker",
    "kubernetes",
    "aws",
    "azure",
    "gcp",
    "firebase",
    "authentication",
    "jwt",
    "oauth",
    "microservices",
    "web application",
    "website",
    "mobile app",
    "android app",
    "ios app",
    "machine learning",
    "deep learning",
    "tensorflow",
    "pytorch",
    "neural network",
    "llm",
    "artificial intelligence",
    "computer vision",
    "nlp",
    "data science",
    "algorithm",
    "data structure",
    "programming",
    "software engineering",
    "source code",
    "debug",
    "bug fix",
    "coding challenge"
]


def contains_coding_keyword(text: str) -> bool:
    """
    Match whole words only.
    Prevents:
        air -> ai
        classify -> class
    """

    text = str(text).lower()

    for keyword in CODING_KEYWORDS:

        pattern = r"\b" + re.escape(keyword.lower()) + r"\b"

        if re.search(pattern, text):
            return True

    return False


def is_good_length(prompt: str) -> bool:

    length = len(prompt)

    return 30 <= length <= 500


def main():

    print("=" * 60)
    print("FILTERING CODING PROMPTS")
    print("=" * 60)

    if not Path(INPUT_FILE).exists():
        print(f"File not found: {INPUT_FILE}")
        return

    df = pd.read_csv(INPUT_FILE)

    print(f"\nOriginal prompts: {len(df):,}")

    df = df.dropna(subset=["prompt"])

    df["prompt"] = df["prompt"].astype(str)

    df = df.drop_duplicates(subset=["prompt"])

    print(f"After removing duplicates: {len(df):,}")

    # Length filter
    df = df[df["prompt"].apply(is_good_length)]

    print(f"After length filter: {len(df):,}")

    # Coding filter
    coding_df = df[
        df["prompt"].apply(contains_coding_keyword)
    ]

    coding_df = coding_df.reset_index(drop=True)

    print(f"\nCoding prompts found: {len(coding_df):,}")

    coding_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(f"\nSaved to: {OUTPUT_FILE}")

    print("\nRandom Sample:\n")

    sample_size = min(20, len(coding_df))

    sample = coding_df.sample(
        n=sample_size,
        random_state=42
    )

    for i, row in enumerate(sample["prompt"], start=1):
        print(f"{i}. {row}")
        print("-" * 100)


if __name__ == "__main__":
    main()