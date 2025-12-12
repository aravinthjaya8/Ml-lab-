# Step 1: Importing the libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Load the dataset
data = pd.read_csv('/Users/aravinthar/Desktop/ML lab/salary_data.csv')
print(data)

# Step 2: Select columns
# Assuming Column 1 = Level, Column 2 = Salary
x = data.iloc[:, :-1].values        # all rows, all columns except last
y = data.iloc[:, -1].values         # all rows, only last column

# Step 3: Fit Random Forest Regressor
from sklearn.ensemble import RandomForestRegressor

regressor = RandomForestRegressor(n_estimators=100, random_state=0)
regressor.fit(x, y)

# Step 4: Predicting a new result
Y_pred = regressor.predict(np.array([[25]]))
print("Prediction for 25 =", Y_pred)

# Step 5: Visualising the results
# Creating smoother curve
X_grid = np.arange(min(x), max(x), 0.01)
X_grid = X_grid.reshape((len(X_grid), 1))

plt.scatter(x, y, color='blue')
plt.plot(X_grid, regressor.predict(X_grid), color='green')

plt.title('Random Forest Regression')
plt.xlabel('Position Level')
plt.ylabel('Salary')
plt.show()
