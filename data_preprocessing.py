
import pandas as pd
import numpy as np

# Define column names
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'restecg', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca', 'thal', 'target'
]

# Load dataset
df = pd.read_csv(
    'dataset/processed.cleveland.data',
    names=columns,
    na_values='?'
)

# Check whether data is loaded correctly
print("Dataset Shape:", df.shape)

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Handle missing values
df['ca'] = df['ca'].fillna(df['ca'].median())
df['thal'] = df['thal'].fillna(df['thal'].mode()[0])

# Check missing values
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# Original target distribution
print("\nOriginal Target Distribution:")
print(df['target'].value_counts().sort_index())

# Convert target into binary classification
df['target'] = (df['target'] > 0).astype(int)

# Updated target distribution
print("\nBinary Target Distribution:")
print(df['target'].value_counts())

# Final dataset shape
print("\nFinal Dataset Shape:")
print(df.shape)

print("\nData preprocessing completed successfully!")
