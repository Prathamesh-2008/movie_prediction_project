import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

data = {
    "trailer_views": [500000, 1500000, 200000, 800000, 100000, 700000, 900000],
    "social_mentions": [12000, 48000, 5000, 30000, 2000, 25000, 31000],
    "user_rating": [8.1, 8.9, 6.7, 7.5, 5.8, 7.9, 8.2],
    "review_score": [7.9, 9.2, 6.0, 8.0, 5.5, 8.1, 8.5]  # This is the target
}

df = pd.DataFrame(data)

X = df[["trailer_views", "social_mentions", "user_rating"]]
y = df["review_score"]

X["trailer_views"] = X["trailer_views"] / 1_000_000
X["social_mentions"] = X["social_mentions"] / 10_000

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

new_movie = pd.DataFrame({
    "trailer_views": [850000],
    "social_mentions": [26000],
    "user_rating": [8.3]
})
new_movie["trailer_views"] = new_movie["trailer_views"] / 1_000_000
new_movie["social_mentions"] = new_movie["social_mentions"] / 10_000

predicted_review = model.predict(new_movie)[0]
print(f"Predicted Review Score: {predicted_review:.2f} / 10")

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Review Score")
plt.ylabel("Predicted Review Score")
plt.title("Actual vs Predicted Movie Review Scores")
plt.grid(True)
plt.show()
