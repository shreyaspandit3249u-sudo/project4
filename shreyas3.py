# Titanic Passenger Survival Study
# Intern Name: Shreyas Pandit
# Intern ID: YOUR_INTERN_ID

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("Titanic-Dataset.csv")

# Display basic information
print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# Data Cleaning
df['Age'] = df['Age'].fillna(df['Age'].median())

# Basic Statistics
print("\nSummary Statistics:")
print(df.describe())

# Survival Count
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=df)
plt.title('Survival Distribution')
plt.xlabel('Survived (0 = No, 1 = Yes)')
plt.ylabel('Count')
plt.show()

# Gender vs Survival
plt.figure(figsize=(6, 4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title('Gender vs Survival')
plt.show()

# Passenger Class vs Survival
plt.figure(figsize=(6, 4))
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title('Passenger Class vs Survival')
plt.show()

# Age Distribution
plt.figure(figsize=(8, 4))
sns.histplot(df['Age'], bins=20, kde=True)
plt.title('Age Distribution')
plt.xlabel('Age')
plt.show()

# Fare Distribution
plt.figure(figsize=(8, 4))
sns.histplot(df['Fare'], bins=20, kde=True)
plt.title('Fare Distribution')
plt.xlabel('Fare')
plt.show()

# Correlation Heatmap
plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include=['number'])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

# Survival Rate by Gender
print("\nSurvival Rate by Gender:")
print(df.groupby('Sex')['Survived'].mean() * 100)

# Survival Rate by Passenger Class
print("\nSurvival Rate by Passenger Class:")
print(df.groupby('Pclass')['Survived'].mean() * 100)

print("\nEDA Completed Successfully!")