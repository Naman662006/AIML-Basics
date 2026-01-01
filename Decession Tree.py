# DECISION TREE CLASSIFIER

from sklearn.tree import DecisionTreeClassifier, plot_tree
import matplotlib.pyplot as plt

# Input data
# Example: Hours studied
X = [[1], [2], [3], [4], [5], [6]]

# Output labels
# 0 = Fail, 1 = Pass
y = [0, 0, 0, 1, 1, 1]

# Create Decision Tree model
model = DecisionTreeClassifier()

# Train model
model.fit(X, y)

# Predict result
prediction = model.predict([[3]])
print("Prediction (0=Fail, 1=Pass):", prediction[0])

# Visualize decision tree
plt.figure(figsize=(10,6))
plot_tree(model, filled=True)
plt.title("Decision Tree")
plt.show()
