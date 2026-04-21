import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v1.0')

# Load the Online News Popularity dataset
df = pd.read_csv('OnlineNewsPopularity.csv')
print("Dataset shape:", df.shape)

# The target variable is 'shares' (number of social media shares)
# Usually the first column is an index or URL – we drop it
X = df.drop(['shares', 'url'], axis=1)   # adjust column name if needed
y = df['shares']

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features (important for polynomial features and regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---- Linear Regression ----
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)
r2_lr = r2_score(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
print("--- Linear Regression ---")
print("R² Score:", r2_lr)
print("RMSE:", rmse_lr)

# ---- Polynomial Regression (degree 2) ----
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

pr = LinearRegression()
pr.fit(X_train_poly, y_train)
y_pred_pr = pr.predict(X_test_poly)
r2_pr = r2_score(y_test, y_pred_pr)
rmse_pr = np.sqrt(mean_squared_error(y_test, y_pred_pr))
print("\n--- Polynomial Regression (degree 2) ---")
print("R² Score:", r2_pr)
print("RMSE:", rmse_pr)

# ---- Visualisation using a single feature (e.g., 'n_tokens_content') ----
feature = 'n_tokens_content'   # number of words in the article

# Prepare data for the chosen feature only
X_train_vis = X_train[[feature]]
X_test_vis = X_test[[feature]]

# Scale that single feature
scaler_vis = StandardScaler()
X_train_vis_scaled = scaler_vis.fit_transform(X_train_vis)
X_test_vis_scaled = scaler_vis.transform(X_test_vis)

# Train linear regression on this single feature
lr_vis = LinearRegression()
lr_vis.fit(X_train_vis_scaled, y_train)
y_pred_vis = lr_vis.predict(X_test_vis_scaled)

# Sort for a smooth line plot
sorted_idx = X_test_vis.values.flatten().argsort()
x_sorted = X_test_vis.values.flatten()[sorted_idx]
y_sorted_pred = y_pred_vis[sorted_idx]

# Plot actual data vs. fitted line
plt.figure(figsize=(8,5))
plt.scatter(X_test_vis, y_test, color='blue', alpha=0.5, label='Actual Data')
plt.plot(x_sorted, y_sorted_pred, color='red', linewidth=2, label='Linear Fit')
plt.xlabel(feature)
plt.ylabel("Number of Shares")
plt.title(f"Linear Regression using '{feature}'")
plt.legend()
plt.show()