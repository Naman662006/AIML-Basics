# KNN CLASSIFIER

from sklearn.neighbors import KNeighborsClassifier
import numpy as np

# Input data
X = np.array([[1], [2], [3], [4], [5], [6]])

# Output labels
# 0 = Fail, 1 = Pass
y = np.array([0, 0, 0, 1, 1, 1])

# Create KNN model (k = 3)
model = KNeighborsClassifier(n_neighbors=3)

# Train model
model.fit(X, y)

# Predict result
prediction = model.predict([[3]])
print("Prediction (0=Fail, 1=Pass):", prediction[0])
