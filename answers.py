import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
# Load the Iris dataset
iris = load_iris()
iris_df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
iris_df['species'] = iris.target
iris_df['species'] = iris_df['species'].map({0: 'setosa', 1: 'versicolor', 2: 'virginica'})
# Display the first 5 rows
print(iris_df.head())
# Check data types and missing values
print(iris_df.info())
print("\nMissing values:\n", iris_df.isnull().sum())
print("\nDataset shape:", iris_df.shape)
# Example code for handling missing values (not needed for Iris dataset)
try:
    # Check for missing values
    if iris_df.isnull().sum().any():
        # Fill missing values with mean for numerical columns
        iris_df.fillna(iris_df.mean(numeric_only=True), inplace=True)
        # For categorical columns, fill with mode
        iris_df['species'].fillna(iris_df['species'].mode()[0], inplace=True)
except Exception as e:
    print(f"Error handling missing values: {e}")
    # Basic statistics for numerical columns
print(iris_df.describe())
# Group by species and compute mean
species_group = iris_df.groupby('species').mean()
print(species_group)