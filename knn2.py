import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier          # corrected typo from 'neighborsClassifier'
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load the dataset
df = pd.read_csv("dry_bean_dataset.csv")
df.head()

# Display data types and missing values
df.info()

# Generate descriptive statistics for numerical features
df.describe()

# Check for missing values per column
df.isnull().sum()

# Drop rows with any missing values (in case there are any)
df.dropna(inplace=True)

# Check for duplicate rows
df.duplicated().sum()

# Remove duplicate rows to avoid bias
df.drop_duplicates(inplace=True)

# Verify that no duplicates remain
df.duplicated().sum()

# Encode the target column 'class' (string labels -> numbers)
le = LabelEncoder()
df['class_encoded'] = le.fit_transform(df['class'])

# Separate features (all columns except original 'class' and new encoded column) and target
X = df.drop(['class', 'class_encoded'], axis=1)
y = df['class_encoded']

# Split into training and test sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features (important for distance‑based algorithms like K‑NN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and train a K‑NN classifier (k=5 is a common default)
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

# Predict on the test set
y_pred = knn.predict(X_test_scaled)

# Evaluate performance
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))