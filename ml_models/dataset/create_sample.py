# create_sample.py

import pandas as pd

df = pd.read_csv("processed/unified_prompts.csv")

sample = df.sample(
    n=5000,
    random_state=42
)

sample.to_csv(
    "processed/sample_5000(1).csv",
    index=False
)

print("Saved 5000 prompts")