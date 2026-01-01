# LINEAR REGRESSION EXAMPLE

# Import required libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Step 1: Create input data (Hours studied)
X = np.array([[1], [2], [3], [4], [5]])

# Step 2: Create output data (Marks scored)
y = np.array([40, 50, 60, 70, 80])

# Step 3: Create Linear Regression model
model = LinearRegression()

# Step 4: Train the model
model.fit(X, y)

# Step 5: Predict for new input
prediction = model.predict([[6]])
print("Predicted marks for 6 hours:", prediction[0])

# Step 6: Visualize the result
plt.scatter(X, y)              # Actual data points
plt.plot(X, model.predict(X))  # Regression line
plt.xlabel("Hours Studied")
plt.ylabel("Marks Scored")
plt.title("Linear Regression Example")
plt.show()
