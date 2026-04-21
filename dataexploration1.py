# Import necessary libraries for data manipulation and visualization
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset (assumes 'hotel_booking.csv' is in the working directory)
df = pd.read_csv("hotel_booking.csv")

# Display the first few rows to understand column names and data types
df.head()

# Check the shape of the dataset (rows, columns)
df.shape

# Get a concise summary of the DataFrame: column names, non‑null counts, data types
df.info()

# Generate descriptive statistics for numerical columns (mean, std, min, max, quartiles)
df.describe()

# Plot the number of bookings per month using a count plot
plt.figure(figsize=(10,5))
sns.countplot(x='arrival_date_month', data=df)
plt.xticks(rotation=45)          # Rotate month labels for better readability
plt.title("Bookings by Month")
plt.show()

# Plot the distribution of lead time (days between booking and arrival)
plt.figure(figsize=(10,5))
sns.histplot(df['lead_time'], bins=50)
plt.title("Lead Time Distribution")
plt.xlabel("Lead Time (days)")
plt.ylabel("Frequency")
plt.show()

# Additional typical EDA: top 10 countries with most bookings
top_countries = df['country'].value_counts().head(10)
plt.figure(figsize=(10,5))
sns.barplot(x=top_countries.values, y=top_countries.index)
plt.title("Top 10 Countries with Bookings")
plt.xlabel("Number of Bookings")
plt.ylabel("Country")
plt.show()