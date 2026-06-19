"""
filter_development_prompts.py

Purpose:
    Extract software development tasks only.

Input:
    processed/coding_prompts.csv

Output:
    processed/development_prompts.csv
"""

import pandas as pd
from pathlib import Path

INPUT_FILE = "processed/coding_prompts.csv"
OUTPUT_FILE = "processed/development_prompts.csv"


# Prompts we WANT
DEVELOPMENT_VERBS = [
    "create",
    "build",
    "develop",
    "implement",
    "design",
    "generate",
    "write",
    "construct",
    "code",
    "program",
    "make",
    "setup",
    "set up",
    "deploy",
    "developing"
]

# Prompts we DON'T want
REMOVE_PREFIXES = [
    "what",
    "why",
    "when",
    "where",
    "who",
    "which",
    "explain",
    "describe",
    "name",
    "list",
    "compare",
    "discuss",
    "define",
    "tell me",
    "can you explain",
    "how does",
    "what are"
]


def is_development_prompt(prompt: str) -> bool:

    prompt = str(prompt).strip().lower()

    # Remove educational/explanatory prompts
    for prefix in REMOVE_PREFIXES:
        if prompt.startswith(prefix):
            return False

    # Keep prompts containing development verbs
    for verb in DEVELOPMENT_VERBS:
        if verb in prompt:
            return True

    return False


def main():

    print("=" * 60)
    print("FILTERING DEVELOPMENT PROMPTS")
    print("=" * 60)

    if not Path(INPUT_FILE).exists():
        print(f"File not found: {INPUT_FILE}")
        return

    df = pd.read_csv(INPUT_FILE)

    print(f"\nCoding prompts: {len(df):,}")

    df = df.dropna(subset=["prompt"])

    df["prompt"] = df["prompt"].astype(str)

    development_df = df[
        df["prompt"].apply(is_development_prompt)
    ]

    development_df = development_df.drop_duplicates(
        subset=["prompt"]
    )

    development_df = development_df.reset_index(drop=True)

    print(
        f"Development prompts found: "
        f"{len(development_df):,}"
    )

    development_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(f"\nSaved to:")
    print(OUTPUT_FILE)

    print("\nRandom Samples:\n")

    sample_size = min(20, len(development_df))

    sample = development_df.sample(
        n=sample_size,
        random_state=42
    )

    for i, prompt in enumerate(
        sample["prompt"],
        start=1
    ):
        print(f"{i}. {prompt}")
        print("-" * 100)


if __name__ == "__main__":
    main()