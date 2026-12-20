
import pandas as pd

data = pd.read_csv("dataset/winequality-red.csv")

print("\nFIRST 5 RECORDS")
print(data.head())

print("\nDATASET SHAPE")
print(data.shape)

print("\nCOLUMN NAMES")
print(data.columns.tolist())

print("\nDATASET INFORMATION")
print(data.info())

print("\nSTATISTICAL SUMMARY")
print(data.describe())

print("\nMISSING VALUES")
print(data.isnull().sum())

print("\nDUPLICATE RECORDS")
print(data.duplicated().sum())
