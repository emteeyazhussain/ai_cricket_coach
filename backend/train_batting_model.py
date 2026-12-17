import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib

df = pd.read_csv("sessions.csv")

features = [
    "head_stability",
    "footwork",
    "bat_speed",
    "timing_score",
    "sweet_spot"
]

target = "batting_score"

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

preds = model.predict(X_test)

print(
    "MAE:",
    mean_absolute_error(y_test, preds)
)

joblib.dump(
    model,
    "backend/batting_score_model.pkl"
)

print("Model Saved")