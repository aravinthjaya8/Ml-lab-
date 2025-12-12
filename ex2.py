
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris
import numpy as np
import matplotlib.pyplot as plt

# Load the Iris dataset
irisData = load_iris()
X = irisData.data          # Features
y = irisData.target        # Target labels

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------------------------
# PART 1: Train KNN model and predict
# ------------------------------------------------------------

knn = KNeighborsClassifier(n_neighbors=7)
knn.fit(X_train, y_train)

print("Predictions on Test Data:")
print(knn.predict(X_test))

# ------------------------------------------------------------
# PART 2: Model Accuracy
# ------------------------------------------------------------

accuracy = knn.score(X_test, y_test)
print("\nModel Accuracy:", accuracy)

# ------------------------------------------------------------
# PART 3: Accuracy vs K-value Graph
# ------------------------------------------------------------

neighbors = np.arange(1, 9)   # K values from 1 to 8
train_accuracy = np.empty(len(neighbors))
test_accuracy = np.empty(len(neighbors))

for i, k in enumerate(neighbors):
    knn_k = KNeighborsClassifier(n_neighbors=k)
    knn_k.fit(X_train, y_train)
    train_accuracy[i] = knn_k.score(X_train, y_train)
    test_accuracy[i] = knn_k.score(X_test, y_test)

# Plot the accuracy graph
plt.plot(neighbors, train_accuracy, label="Training Accuracy")
plt.plot(neighbors, test_accuracy, label="Testing Accuracy")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Accuracy")
plt.legend()
plt.title("KNN Accuracy vs K Value")
plt.show()
