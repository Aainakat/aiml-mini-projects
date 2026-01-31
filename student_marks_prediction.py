from sklearn.linear_model import LinearRegression
import numpy as np

# study hours
X = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)
# marks
y = np.array([35, 40, 50, 60, 70])

model = LinearRegression()
model.fit(X, y)

prediction = model.predict([[6]])
print("Predicted marks for 6 hours study:", prediction[0])
