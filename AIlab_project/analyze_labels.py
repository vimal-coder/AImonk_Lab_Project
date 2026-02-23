import pandas as pd
import numpy as np

# Load labels
file_path = 'labels.txt'
# Based on the view_file, it's space separated and no header
df = pd.read_csv(file_path, sep='\s+', header=None, names=['image_name', 'Attr1', 'Attr2', 'Attr3', 'Attr4'])

print("Initial data head:")
print(df.head())

# Distribution check
for col in ['Attr1', 'Attr2', 'Attr3', 'Attr4']:
    print(f"\nDistribution for {col}:")
    print(df[col].value_counts(dropna=False))

# Replace NA with -1
df_numeric = df.replace('NA', -1)
for col in ['Attr1', 'Attr2', 'Attr3', 'Attr4']:
    df_numeric[col] = pd.to_numeric(df_numeric[col])

print("\nNumeric data counts:")
for col in ['Attr1', 'Attr2', 'Attr3', 'Attr4']:
    print(f"\n{col}:")
    print(df_numeric[col].value_counts())
