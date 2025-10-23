# NBA Player Points Prediction Model
This project uses machine learning to predict NBA player's expected points in future games and estimate the probability of going over or under a given betting line.

It uses player game logs, team defensive averages, and contextual features such as rest days and home-court advantage to make accurate, data-driven prediction.

### Requirements
The following dependencies are required:
```
pandas
numpy
scikit-learn
nba_api
tqdm
scipy
joblib
```
Install with:
```
pip install -r requirements.txt
```

## 1. Model Preparation
Follow these steps to build your dataset and train the model.
### Step 1: Collect Player Game Data
```bash
python scr/data_collector.py
```
The script downloads per-game stats for each player in a season and saves them.

### Step 2: Process and Merge Features
Use your data processing script to merge rolling player stats, opponent averages, rest days, and home/away flags.
```bash
python scr/feature_extraction.py
```

### Step 3: Train the Regression Model
Train a regression model (XGBoost) to predict points scored (*PTS*):
```bash
python src/train_regression_model.py
```
The model gets saved into the *models* folder.

## 2. Command-Line Interface (CLI)
Once your model and data are ready, you can make predictions directly from the terminal using `predictor.py`.

### Usage
Example input:
```bash
python predict_points.py "Luka Doncic" "BOS" --home --rest_days 2 --line 30.5
```
Example output:
```
-------------------------------------
Luka Doncic vs BOS
Predicted points: 31.4
Probability OVER 30.5: 63.2%
Probability UNDER 30.5: 36.8%
-------------------------------------
```

### Arguments
| Argument      | Type    | Required | Description                                                  |
| ------------- | ------- | -------- | ------------------------------------------------------------ |
| `player_name` | `str`   | ✅        | Full name of the player (e.g. `"LeBron James"`)              |
| `opponent`    | `str`   | ✅        | Opponent team abbreviation (e.g. `"BOS"`, `"DAL"`, `"GSW"`)  |
| `--home`      | `flag`  | ❌        | Add this flag if the game is **at home**                     |
| `--rest_days` | `int`   | ❌        | Number of rest days before the game (default: `2`)           |
| `--line`      | `float` | ❌        | The bookmaker’s over/under line for points (default: `25.5`) |