import pandas as pd

train_df = pd.read_csv("processed/train.csv")
val_df = pd.read_csv("processed/validation.csv")
test_df = pd.read_csv("processed/test.csv")

print(len(train_df))
print(len(val_df))
print(len(test_df))