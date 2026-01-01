# CONFUSION MATRIX EXAMPLE

# Import required library
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# Step 1: Actual values
y_true = [0, 1, 0, 1, 0, 1, 1, 0]

# Step 2: Predicted values
y_pred = [0, 1, 1, 1, 0, 0, 1, 0]

# Step 3: Create confusion matrix
cm = confusion_matrix(y_true, y_pred)

print("Confusion Matrix:")
print(cm)

# Step 4: Classification report
print("\nClassification Report:")
print(classification_report(y_true, y_pred))

# Step 5: Visualize confusion matrix
sns.heatmap(cm, annot=True, fmt="d")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
