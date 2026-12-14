
from datasets import load_dataset
from itertools import islice
import pandas as pd

dataset = load_dataset(
    "nuhuibrahim/recifine",
    split="train",
    streaming=True
)

print(dataset)

sample = pd.DataFrame(list(islice(dataset, 1000)))

print("\nDataset shape:")
print(sample.shape)

print("\nColumn types:")
print(sample.dtypes)

print("\nMissing values:")
print(sample.isna().sum())

print("\nSources:")
print(sample["source"].value_counts())

print("\nUnique titles:")
print(sample["title"].nunique())

print("\nExample recipe:")
for column, value in sample.iloc[0].items():
    print(f"{column}: {value}")
