import pandas as pd
import numpy as np
from tqdm import tqdm

def load_data(path="../data/player_game_logs_2023_24.csv"):
    """
    Load player game logs data from a CSV file.
    """
    df = pd.read_csv(path)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df.sort_values(by=['PLAYER_NAME', 'GAME_DATE'], inplace=True)
    return df

def add_home_away(df):
    """
    Add binary column for home (1) and away (0) games.
    """
    df["HOME_GAME"] = df["MATCHUP"].apply(lambda x: 0 if "@" in x else 1)
    return df

def rest_days(df):
    """
    Calculate rest days between games for each player.
    """
    df['REST_DAYS'] = (
        df.groupby('PLAYER_NAME')['GAME_DATE']
        .diff()
        .dt.days
        .fillna(3)
    )
    return df

def add_rolling_averages(df, window=5):
    """
    Add rolling average stats for key metrics over the last N games.
    """

    rolling_features = ['PTS', 'FGA', 'FGM', 'REB', 'AST', 'MIN']
    for feature in rolling_features:
        df[f"{feature}_ROLLING_{window}"] = (
            df.groupby('PLAYER_NAME')[feature]
            .transform(lambda x: x.rolling(window, min_periods=1).mean())
        )
    return df

def extract_opponent(df):
    """
    Extract opponent team abbreviation from the MATCHUP column.
    """
    df['OPPONENT'] = df['MATCHUP'].apply(lambda x: x.split(' ')[-1])
    return df

def add_opponent_stats(df):
    """
    Add opponent defensive context - average points allowed per game.
    For simplicity, compute from the same dataset.
    """

    #opponent_points = (
    #    df.groupby('OPPONENT')['PTS'].mean().reset_index().rename(columns={'PTS': 'OPPONENT_AVG_PTS_ALLOWED'})
    #)
    #df = df.merge(opponent_points, on='OPPONENT', how='left')

    df["TEAM"] = df["MATCHUP"].apply(lambda x: x.split(" ")[0])

    # Sum player points per team per game
    team_points = (
        df.groupby(["TEAM", "GAME_ID"])["PTS"]
        .sum()
        .reset_index()
        .rename(columns={"PTS": "TEAM_TOTAL_PTS"})
    )

    # Merge back so we know how many points each team scored in each game
    df = df.merge(team_points, on=["TEAM", "GAME_ID"], how="left")

    # Now compute average points scored *against* each opponent
    opponent_points = (
        df.groupby("OPPONENT")["TEAM_TOTAL_PTS"]
        .mean()
        .reset_index()
        .rename(columns={"TEAM_TOTAL_PTS": "OPP_AVG_PTS_ALLOWED"})
    )

    # Merge back to main DataFrame
    df = df.merge(opponent_points, on="OPPONENT", how="left")

    return df

def add_avg_vs_opponent(df):
    """
    Add average points scored against each opponent.
    """
    avg_vs_opponent = (
        df.groupby(['PLAYER_NAME', 'OPPONENT'])['PTS']
        .mean()
        .reset_index()
        .rename(columns={'PTS': 'AVG_PTS_VS_OPPONENT'})
    )
    df = df.merge(avg_vs_opponent, on=['PLAYER_NAME', 'OPPONENT'], how='left')
    return df

def clean_and_engineer_features(path="../data/player_game_logs_2024_25.csv"):
    """
    Load data and perform feature engineering.
    """
    
    print("Loading data...")
    df = load_data(path)

    print("Processing features...")
    df = add_home_away(df)
    df = rest_days(df)
    df = extract_opponent(df)
    df = add_rolling_averages(df, window=5)
    df = add_avg_vs_opponent(df)
    #df = add_opponent_stats(df)

    # Drop unnecessary columns
    keep_columns = [
        "PLAYER_NAME", "GAME_DATE", "OPPONENT", "PTS", "HOME_GAME", "REST_DAYS",
        "PTS_ROLLING_5", "FGA_ROLLING_5", "FGM_ROLLING_5", "REB_ROLLING_5", 
        "AST_ROLLING_5", "MIN_ROLLING_5", "AVG_PTS_VS_OPPONENT"
    ]

    print("Feature engineering complete.")

    df = df[keep_columns]
    df.to_csv("../data/processed_player_game_logs_2024_25.csv", index=False)
    print("Processed data saved to data/processed_player_game_logs_2024_25.csv")

    return df

if __name__ == "__main__":
    df = clean_and_engineer_features()
    print(df.head(10))