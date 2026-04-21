import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# Assuming a model 'model' has already been trained (e.g., on bank marketing data)
# The PDF shows feature importance for features like 'duration', 'nr.employed', etc.
# Here we reconstruct the typical workflow:

# Load the bank marketing dataset (example path – adjust as needed)
# df = pd.read_csv('bank.csv', sep=';')
# X = df.drop('y', axis=1)
# y = df['y'].map({'no':0, 'yes':1})   # encode target

# from sklearn.tree import DecisionTreeClassifier
# model = DecisionTreeClassifier(max_depth=5, random_state=42)
# model.fit(X, y)

# Create a DataFrame to display feature importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})
feature_importance = feature_importance.sort_values(by='Importance', ascending=False)
print("Top 10 Important Features:")
print(feature_importance.head(10))

# Visualize the decision tree (larger figure for better readability)
plt.figure(figsize=(30, 15), dpi=200)
plot_tree(model,
          feature_names=X.columns,
          class_names=['No', 'Yes'],
          filled=True,
          fontsize=10)
plt.title("Decision Tree Visualization", fontsize=16)
plt.show()