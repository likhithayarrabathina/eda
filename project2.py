# Step 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 2: Load dataset
# You can replace this with your dataset file path
data = pd.read_csv('your_dataset.csv')  # Example: 'data.csv'

# Step 3: Explore dataset structure
print("First 5 rows of the dataset:")
print(data.head())

print("\nDataset info:")
print(data.info())

print("\nStatistical summary:")
print(data.describe())

print("\nChecking for missing values:")
print(data.isnull().sum())

# Step 4: Explore categorical variables
categorical_cols = data.select_dtypes(include=['object']).columns
for col in categorical_cols:
    print(f"\nValue counts for '{col}':")
    print(data[col].value_counts())

# Step 5: Visualize distributions of numerical variables
numerical_cols = data.select_dtypes(include=['int64', 'float64']).columns
for col in numerical_cols:
    plt.figure(figsize=(6,4))
    sns.histplot(data[col], kde=True, bins=20)
    plt.title(f'Distribution of {col}')
    plt.show()

# Step 6: Correlation analysis
plt.figure(figsize=(8,6))
correlation_matrix = data.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

# Step 7: Detect anomalies/outliers using boxplots
for col in numerical_cols:
    plt.figure(figsize=(6,4))
    sns.boxplot(x=data[col])
    plt.title(f'Boxplot of {col}')
    plt.show()

# Step 8: Test simple hypotheses (example: relation between two variables)
if len(numerical_cols) >= 2:
    plt.figure(figsize=(6,4))
    sns.scatterplot(x=data[numerical_cols[0]], y=data[numerical_cols[1]])
    plt.title(f'Scatter plot: {numerical_cols[0]} vs {numerical_cols[1]}')
    plt.show()
