# Import libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset
data = pd.read_csv("dataset.csv")

# Display first 5 rows
print("First 5 rows of the dataset:")
print(data.head())

# Select input (features) and output (target)
X = data[["Voltage", "Current", "Hour"]]
y = data["Power"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Predict on test data
predictions = model.predict(X_test)

# Calculate Mean Absolute Error
error = mean_absolute_error(y_test, predictions)
from sklearn.metrics import r2_score

accuracy = r2_score(y_test, predictions)

print("\n========== MODEL PERFORMANCE ==========")
print(f"Mean Absolute Error (MAE): {error:.2f} W")
print(f"R² Score: {accuracy:.4f}")
print("=======================================\n")

print("\nModel trained successfully!")
print("Mean Absolute Error:", round(error, 2))

# Take user input
print("\nEnter values to predict power")

voltage = float(input("Voltage (V): "))
current = float(input("Current (A): "))
hour = int(input("Hour (0-23): "))

new_data = [[voltage, current, hour]]

predicted_power = model.predict(new_data)

print(f"\nPredicted Power: {predicted_power[0]:.2f} W")

# Plot graph
# Plot graph
plt.figure(figsize=(8,6))

# Scatter plot of actual vs predicted values
plt.scatter(y_test, predictions, color='blue', label='Predicted Values')

# Draw the perfect prediction line
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--',
         label='Perfect Prediction')

# Labels and title
plt.xlabel("Actual Power (Watts)")
plt.ylabel("Predicted Power (Watts)")
plt.title("Machine Learning Based Electrical Load Prediction")

# Show legend and grid
plt.legend()
plt.grid(True)

# Display the graph
plt.show()