
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the cleaned dataset
columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'restecg', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca', 'thal', 'target'
]

df = pd.read_csv(
    'dataset/processed.cleveland.data',
    names=columns,
    na_values='?'
)

# Handle missing values
df['ca'] = df['ca'].fillna(df['ca'].median())
df['thal'] = df['thal'].fillna(df['thal'].mode()[0])

# Convert target into binary classification
df['target'] = (df['target'] > 0).astype(int)

sns.set_style("whitegrid")

# 1. Heart disease distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='target')
plt.title("Heart Disease Distribution")
plt.xlabel("Target (0 = No Disease, 1 = Disease)")
plt.ylabel("Number of Patients")
plt.show()

# 2. Age distribution
plt.figure(figsize=(7, 4))
sns.histplot(data=df, x='age', bins=20, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

# 3. Cholesterol distribution
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x='target', y='chol')
plt.title("Cholesterol Distribution by Heart Disease Class")
plt.xlabel("Target (0 = No Disease, 1 = Disease)")
plt.ylabel("Cholesterol")
plt.show()

# 4. Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)
plt.title("Feature Correlation Heatmap")
plt.show()

print("EDA completed successfully!")
