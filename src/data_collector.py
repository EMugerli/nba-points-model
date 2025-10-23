import pandas as pd
from nba_api.stats.endpoints import playergamelog, teamgamelog
from nba_api.stats.static import players, teams
from tqdm import tqdm
import time

def get_player_game_logs(season="2024-25", limit=50):
    """
    Fetch player game logs for a given NBA season.
    season: str - The NBA season in 'YYYY-YY' format.
    limit: int - The maximum number of game logs to fetch per player.
    """
    all_players = players.get_active_players()

    if limit is not None:
        all_players = all_players[:limit]

    all_logs = []

    for player in tqdm(all_players, desc="Fetching player game logs"):
        try:
            player_id = player['id']
            gamelog = playergamelog.PlayerGameLog(player_id=player_id, season=season)
            df = gamelog.get_data_frames()[0]
            df['PLAYER_NAME'] = player['full_name']
            all_logs.append(df)
            time.sleep(0.6)
        except Exception as e:
            print(f"Error fetching data for {player['full_name']}: {e}")

    if not all_logs:
        return pd.DataFrame()
        
    data = pd.concat(all_logs, ignore_index=True)
    return data

def get_team_game_logs(season="2023"):
    """
    Fetch team game logs for a given NBA season.
    season: str - The NBA season in 'YYYY-YY' format.
    """

    all_teams = teams.get_teams()
    all_logs = []

    for team in tqdm(all_teams, desc="Fetching team game logs"):
        try:
            team_id = team["id"]
            gamelog = teamgamelog.TeamGameLog(team_id=team_id, season=season)
            df = gamelog.get_data_frames()[0]
            df["TEAM_NAME"] = team["full_name"]
            all_logs.append(df)
            print(f"Fetched logs for {team['full_name']}")
            time.sleep(0.6)
        except Exception as e:
            print(f"Error fetching {team['full_name']}: {e}")

    if not all_logs:
        return pd.DataFrame()
        
    team_df = pd.concat(all_logs, ignore_index=True)
    team_df.to_csv("../data/team_game_logs_2023_24.csv", index=False)
    print("Saved team game logs to data/team_game_logs_2023_24.csv")
    return team_df

if __name__ == "__main__":
    df = get_player_game_logs(season="2024-25", limit=None)
    print(df.head())

    #get_team_game_logs(season="2024-25")

    df.to_csv("../data/player_game_logs_2024_25.csv", index=False)
    print("Data saved to data/player_game_logs_2024_25.csv")
