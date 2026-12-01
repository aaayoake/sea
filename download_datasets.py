# from datasets import load_dataset

# # Downloads and caches all splits (train, validation, test)
# dataset = load_dataset("thu-coai/esconv")

# # Inspect the structure and first training example
# print(dataset)
# # print(dataset["train"][0])

# # dataset["train"].to_json("esconv_train.json")

# print(dataset["validation"][0])

# dataset["validation"].to_json("esconv_val.json")
# # Or export to CSV:
# # dataset["train"].to_csv("esconv_train.csv", index=False)

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# 1. Load your JSON file (works for JSON Lines exported by .to_json())
df = pd.read_json("mental_health_dataset.json", lines=True)

# Drop missing or duplicate (Context, Response) pairs if any exist
df = df.dropna(subset=["Context", "Response"]).drop_duplicates()

# 2. Split 90/10 grouped by 'Context' to prevent prompt leakage
splitter = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
train_idx, val_idx = next(splitter.split(df, groups=df["Context"]))

train_df = df.iloc[train_idx].reset_index(drop=True)
val_df = df.iloc[val_idx].reset_index(drop=True)

# 3. Export back to JSON Lines
train_df.to_json("mental_health_train_split.json", orient="records", lines=True)
val_df.to_json("mental_health_val_split.json", orient="records", lines=True)

# 4. Verify zero prompt overlap and check split sizes
overlap = set(train_df["Context"]).intersection(set(val_df["Context"]))
print(f"Train rows: {len(train_df)} | Val rows: {len(val_df)}")
print(f"Overlapping Contexts: {len(overlap)}")  # Should be 0