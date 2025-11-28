from sklearn.linear_model import LinearRegression
import numpy as np
import pickle

# Training data
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 6, 8, 10])  # pattern: multiply by 2

# AI model train karo
model = LinearRegression()
model.fit(X, y)

# Model save karo
with open("ai_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("AI model bana aur save ho gaya! (ai_model.pkl)")
