

# Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#  Load Dataset (train.csv from Kaggle)
df = pd.read_csv("train.csv")

#  Basic Data Understanding
print("First 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Step 4: Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())


# DATA CLEANING

#  Fill missing Age values with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Drop Cabin column (too many missing values)
df.drop('Cabin', axis=1, inplace=True)

# Fill missing Embarked values with mode
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Verify missing values after cleaning
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# EXPLORATORY DATA ANALYSIS (EDA)

#  Survival Count
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.show()

# Survival by Gender
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Gender")
plt.show()

# Survival by Passenger Class
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Survival by Passenger Class")
plt.show()

# Age Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Age'], bins=30, kde=True)
plt.title("Age Distribution")
plt.show()

#  Fare Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['Fare'], bins=30, kde=True)
plt.title("Fare Distribution")
plt.show()

#  Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()


# FEATURE ENGINEERING

#Convert Sex to numerical
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

#Convert Embarked to numerical using One-Hot Encoding
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# FINAL DATASET

print("\nFinal Cleaned Dataset Preview:")
print(df.head())

print("\nFinal Dataset Info:")
print(df.info())
