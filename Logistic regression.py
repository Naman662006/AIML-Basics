# LOGISTIC REGRESSION EXAMPLE

# Import required libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# Step 1: Input data
# Example: Hours studied
X = np.array([[1], [2], [3], [4], [5], [6]])

# Step 2: Output data
# 0 = Fail, 1 = Pass
y = np.array([0, 0, 0, 1, 1, 1])

# Step 3: Create Logistic Regression model
model = LogisticRegression()

# Step 4: Train the model
model.fit(X, y)

# Step 5: Predict result
result = model.predict([[3]])
print("Prediction for 3 hours:", result[0])

# Step 6: Predict probability
probability = model.predict_proba([[3]])
print("Probability:", probability)
