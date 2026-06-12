import pandas as pd

df = pd.read_csv("nigeria_messy_sales_dataset.csv")

print(df.columns.tolist())

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("nigeria_messy_sales_dataset.csv")

# Remove missing values
df = df.dropna()

# Convert Sale Date to datetime
df["Sale Date"] = pd.to_datetime(df["Sale Date"])

# Sort by date
df = df.sort_values("Sale Date")

# Create numerical time index
df["Time_Index"] = range(len(df))

# Input and output
X = df[["Time_Index"]]
y = df["Total Sale"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Predictions
predictions = model.predict(X)

# Accuracy
print("Mean Absolute Error:", mean_absolute_error(y, predictions))
print("R2 Score:", r2_score(y, predictions))

# Predict next 10 sales records
future = [[len(df) + i] for i in range(1, 11)]
future_predictions = model.predict(future)

print("\nFuture Sales Predictions:")
for i, value in enumerate(future_predictions, start=1):
    print(f"Future Period {i}: {value:.2f}")

# Graph
plt.figure(figsize=(10, 5))
plt.scatter(df["Time_Index"], y, label="Actual Sales")
plt.plot(df["Time_Index"], predictions, label="Predicted Sales")
plt.xlabel("Time Index")
plt.ylabel("Total Sale")
plt.title("Predictive Analytics Using Historical Sales Data")
plt.legend()
plt.show()