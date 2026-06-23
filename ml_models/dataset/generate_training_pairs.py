import pandas as pd
import re
import random

INPUT_FILE = "processed/development_prompts.csv"
OUTPUT_FILE = "processed/train_dataset.csv"

random.seed(42)

# Common words to ignore when creating keywords
STOP_WORDS = {
    "a", "an", "the", "to", "for", "of",
    "in", "on", "with", "using", "and",
    "that", "will", "is", "are", "be",
    "this", "these", "into", "from"
}


def clean_words(text):
    """Extract meaningful words from a prompt."""

    words = re.findall(
        r"\b[a-zA-Z0-9+#.]+\b",
        text.lower()
    )

    return [
        word
        for word in words
        if word not in STOP_WORDS
    ]


def generate_bad_prompts(prompt):
    """
    Generate simplified versions of a prompt.
    These act as 'bad prompts' for training.
    """

    words = clean_words(prompt)

    if len(words) < 3:
        return []

    bad_versions = []

    # First 2 keywords
    bad_versions.append(
        " ".join(words[:2])
    )

    # First 3 keywords
    bad_versions.append(
        " ".join(words[:3])
    )

    # Random keyword combination
    bad_versions.append(
        " ".join(
            random.sample(
                words,
                min(3, len(words))
            )
        )
    )

    # Technical keywords only
    technical_words = [
        word
        for word in words
        if len(word) > 4
    ]

    if len(technical_words) >= 2:
        bad_versions.append(
            " ".join(technical_words[:2])
        )

    return list(set(bad_versions))


def main():

    print("=" * 60)
    print("GENERATING TRAINING PAIRS")
    print("=" * 60)

    df = pd.read_csv(INPUT_FILE)

    dataset = []

    for prompt in df["prompt"]:

        prompt = str(prompt).strip()

        bad_prompts = generate_bad_prompts(
            prompt
        )

        for bad_prompt in bad_prompts:

            dataset.append({
                "input_text":
                    f"Improve this coding prompt: {bad_prompt}",
                "target_text":
                    prompt
            })

    train_df = pd.DataFrame(dataset)

    train_df = (
        train_df
        .drop_duplicates()
        .dropna()
    )

    train_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"\nTraining Pairs Generated: {len(train_df):,}"
    )

    print(
        f"Saved to: {OUTPUT_FILE}"
    )

    print("\nSample Examples:\n")

    sample = train_df.sample(
        min(10, len(train_df)),
        random_state=42
    )

    print(sample)


if __name__ == "__main__":
    main()