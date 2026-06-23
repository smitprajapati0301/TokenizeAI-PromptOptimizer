import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv(
    "processed/train_dataset.csv"
)

# 80% train, 20% temp
train_df, temp_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)

# Split remaining 20% into validation and test
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    random_state=42
)

train_df.to_csv(
    "processed/train.csv",
    index=False
)

val_df.to_csv(
    "processed/validation.csv",
    index=False
)

test_df.to_csv(
    "processed/test.csv",
    index=False
)

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))