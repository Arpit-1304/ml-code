import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load the dry bean dataset (same as in Lab2)
df = pd.read_csv("dry_bean_dataset.csv")

# Data cleaning: drop missing values and duplicates (if any)
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

# Encode the target column 'class'
le = LabelEncoder()
df['class_encoded'] = le.fit_transform(df['class'])

# Separate features and target
X = df.drop(['class', 'class_encoded'], axis=1)
y = df['class_encoded']

# Split into training and test sets (80/20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features (SVM is sensitive to feature scales)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create an SVM classifier with RBF kernel (non-linear, works well for most problems)
svm = SVC(kernel='rbf', random_state=42)

# Optionally, perform hyperparameter tuning with GridSearchCV
# param_grid = {'C': [0.1, 1, 10], 'gamma': [0.01, 0.1, 1]}
# grid = GridSearchCV(svm, param_grid, cv=5, scoring='accuracy')
# grid.fit(X_train_scaled, y_train)
# best_svm = grid.best_estimator_
# print("Best parameters:", grid.best_params_)

# For simplicity, train with default C=1.0 and gamma='scale'
svm.fit(X_train_scaled, y_train)

# Predict on test set
y_pred = svm.predict(X_test_scaled)

# Evaluate performance
print("--- Support Vector Machine ---")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))

# If you want to compare with K‑NN from Lab2, you can compute cross-validation scores
from sklearn.model_selection import cross_val_score
svm_cv = cross_val_score(svm, X_train_scaled, y_train, cv=5, scoring='accuracy')
print("\nCross-validation accuracy (mean ± std): {:.3f} ± {:.3f}".format(svm_cv.mean(), svm_cv.std()))