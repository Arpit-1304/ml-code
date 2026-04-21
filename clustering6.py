import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# Load the sensor dataset (the PDF mentions features: p2.5, DEAP, TEMP, PRES, I1...I54)
# Assuming the data is in a CSV file named 'sensor_data.csv'
df = pd.read_csv('sensor_data.csv')

# Select the relevant feature columns (all except an index or timestamp)
features = df.columns.tolist()   # adjust if there are non‑feature columns

# Standardize the data (clustering algorithms are sensitive to scale)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

# Apply DBSCAN (eps and min_samples are hyperparameters – typical values)
# eps: maximum distance between two samples to be considered neighbours
# min_samples: minimum number of points to form a dense region
db = DBSCAN(eps=0.5, min_samples=5)
final_labels = db.fit_predict(X_scaled)

# -1 indicates noise points; others are cluster labels (0,1,2,...)

# Create a DataFrame with original data plus cluster labels
df_result = df.copy()
df_result['Cluster'] = final_labels

# Compute cluster profiles: mean of each feature per cluster (excluding noise)
print("Cluster-wise Feature Means (excluding noise)")
cluster_profile = df_result[df_result['Cluster'] != -1].groupby('Cluster')[features].mean().round(2)
print(cluster_profile)

# Show cluster sizes
print("\nCluster Sizes")
print(df_result['Cluster'].value_counts().sort_index())

# Optional: Visualize the first two features coloured by cluster
plt.figure(figsize=(8,6))
scatter = plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=final_labels, cmap='viridis', s=5)
plt.colorbar(scatter, label='Cluster (‑1 = noise)')
plt.xlabel(features[0])
plt.ylabel(features[1])
plt.title("DBSCAN Clustering Results")
plt.show()