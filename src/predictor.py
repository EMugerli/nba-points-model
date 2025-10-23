import pandas as pd
import joblib
import numpy as np
import scipy.stats as st
from nba_api.stats.static import players, teams
import os
import argparse

MODEL_PATH = "../models/player_points_regressor_v2.pkl"
PLAYER_DATA_PATH = "../data/processed_player_game_logs_2024_25.csv"

# Load the trained model
model = joblib.load(MODEL_PATH)

def prepare_input(player_name, opponent, home, rest_days, player_history_df):
    """
    Build a single-row dataframe of model features for a future matchup.
    """

    player_games = player_history_df[player_history_df['PLAYER_NAME'] == player_name].sort_values(by='GAME_DATE')
    
    if player_games.empty:
        raise ValueError(f"No historical data found for player: {player_name}")
    
    last_5 = player_games.tail(5)

    avg_pts = player_games.tail(1)['PTS_ROLLING_5'].values[0]
    avg_min = player_games.tail(1)['MIN_ROLLING_5'].values[0]
    avg_fga = player_games.tail(1)['FGA_ROLLING_5'].values[0]
    avg_fgm = player_games.tail(1)['FGM_ROLLING_5'].values[0]
    avg_reb = player_games.tail(1)['REB_ROLLING_5'].values[0]
    avg_ast = player_games.tail(1)['AST_ROLLING_5'].values[0]
    avg_pts_vs_opp = player_games[player_games['OPPONENT'] == opponent]['PTS'].mean()

    row = pd.DataFrame([{
        'HOME_GAME': 1 if home else 0,
        'REST_DAYS': rest_days,
        'PTS_ROLLING_5': avg_pts,
        'FGA_ROLLING_5': avg_fga,
        'FGM_ROLLING_5': avg_fgm,
        'REB_ROLLING_5': avg_reb,
        'AST_ROLLING_5': avg_ast,
        'MIN_ROLLING_5': avg_min,
        'AVG_PTS_VS_OPPONENT': avg_pts_vs_opp if not np.isnan(avg_pts_vs_opp) else 0
    }])

    return row

def predict_player_points(player_name, opponent, home, rest_days, player_history_df):
    """
    Predict points for a player in a future game.
    player_name: str - Name of the player.
    opponent: str - Opponent team abbreviation.
    home: bool - True if home game, False if away.
    rest_days: int - Number of rest days before the game.
    player_history_df: pd.DataFrame - DataFrame containing historical player game logs.
    """

    X_pred = prepare_input(player_name, opponent, home, rest_days, player_history_df)
    predicted_points = model.predict(X_pred)[0]
    return predicted_points

def predict_over_under(pred_points, std=5, line=25.5):
    prob_over = 1 - st.norm.cdf(line, loc=pred_points, scale=std)
    return prob_over

def run_cli():
    parser = argparse.ArgumentParser(description="Predict NBA player points for a future game.")
    parser.add_argument("player_name", type=str, help="Name of the player (e.g., 'LeBron James').")
    parser.add_argument("opponent", type=str, help="Opponent team abbreviation (e.g., 'LAL').")
    parser.add_argument("--home", action="store_true", help="Flag if the game is at home.")
    parser.add_argument("--rest_days", type=int, default=2, help="Number of rest days before the game.")
    parser.add_argument("--line", type=float, default=25.5, help="Over/Under line for points.")
    args = parser.parse_args()

    player_history_df = pd.read_csv(PLAYER_DATA_PATH)

    try:

        pred_points = predict_player_points(
            args.player_name,
            args.opponent,
            args.home,
            args.rest_days,
            player_history_df
        )

        prob_over = predict_over_under(pred_points, std=5, line=args.line)

        print("\n-------------------------------------")
        print(f"{args.player_name} vs {args.opponent}")
        print(f"Predicted points: {pred_points:.1f}")
        print(f"Probability OVER {args.line}: {prob_over * 100:.1f}%")
        print(f"Probability UNDER {args.line}: {(1 - prob_over) * 100:.1f}%")
        print("-------------------------------------\n")

    except Exception as e:
        print(f"Error occurred: {e}")

if __name__ == "__main__":
    run_cli()