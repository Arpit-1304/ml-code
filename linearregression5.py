import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v1.0')

# Load the California housing dataset
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target
print("Dataset shape:", df.shape)
df.head()

# Check for missing values
print("Missing values:\n", df.isnull().sum())

# Split features and target
X = df.drop('target', axis=1)
y = df['target']

# Split into training and test sets (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# Standardize features (important for regression when features have different scales)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# (Optional) Display summary statistics and data types
df.info()
df.describe()

# Visualize the distribution of house prices
plt.figure(figsize=(6,4))
plt.hist(df['target'], bins=40)
plt.title("House Price Distribution")
plt.xlabel("Price (in $100,000s)")
plt.ylabel("Frequency")
plt.show()

# Scatter plots for selected features vs. price
features = ['MedInc', 'AveRooms', 'HouseAge']
plt.figure(figsize=(10,6))
for i, col in enumerate(features):
    plt.subplot(1, 3, i+1)
    plt.scatter(df[col], df['target'], alpha=0.5)
    plt.title(f"{col} vs Price")
    plt.xlabel(col)
    plt.ylabel("Price")
plt.tight_layout()
plt.show()