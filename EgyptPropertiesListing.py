import pandas as pd
df = pd.read_csv('Salary_dataset.csv', index_col=0) 
print(df.head())

print(f"\nDataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

y = df['Salary']
X = df[['YearsExperience']] 

print("\nInput Features (X):")
print(X.head())

print("\nOutput/Target (y):")
print(y.head())

import numpy as np

X = X.to_numpy()
y = y.to_numpy()

X = np.column_stack([X, np.ones(len(X))])

print("X with ones column:")
print(X[:5])

def calculate_weights(X, y):
    X_T = X.T
    XT_X = np.dot(X_T, X)
    XT_y = np.dot(X_T, y)
    
    try:
        XT_X_inv = np.linalg.inv(XT_X)
        W = np.dot(XT_X_inv, XT_y)
        return W
    except np.linalg.LinAlgError:
        print("Error: Matrix cannot be inverted")
        return None

# Calculate weights
W = calculate_weights(X, y)

print("\nCoefficients and b value:")
coefficient = W[0]  # coefficient for YearsExperience
b_value = W[1]      # bias/intercept value

print(f"Coefficient: {coefficient}")
print(f"b value: {b_value}")
print(f"Equation: y = {coefficient} * x + {b_value}")