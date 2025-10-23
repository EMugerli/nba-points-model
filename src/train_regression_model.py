import pandas as pd
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("../data/processed_player_game_logs_2024_25.csv")

features = ["HOME_GAME", "REST_DAYS", "PTS_ROLLING_5", "FGA_ROLLING_5", "FGM_ROLLING_5", "REB_ROLLING_5", "AST_ROLLING_5", "MIN_ROLLING_5", "AVG_PTS_VS_OPPONENT"]
X = df[features]
y = df["PTS"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"Mean Squared Error: {mae}")
print(f"R^2 Score: {r2}")

# save predictions for evaluation
results = df.loc[X_test.index].copy()
results["PREDICTED_PTS"] = predictions
results.to_csv("../data/predicted_player_points.csv", index=False)
print("Predictions saved to data/predicted_player_points.csv")

# save the model
joblib.dump(model, "../models/player_points_regressor_v2.pkl")