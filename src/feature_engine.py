
# Football Match Predictor V2
# Feature Engineering Engine

import pandas as pd
import numpy as np
from collections import defaultdict, deque


def initialize_team():
    return {
        "matches": 0,
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "goals_scored": [],
        "goals_conceded": [],
        "shots": [],
        "shots_on_target": [],
        "corners": [],
        "yellow_cards": [],
        "points": [],
        "home_goals":[],
        "away_goals":[],
        "home_shots":[],
        "away_shots":[],
        "home_wins":0,
        "away_wins":0,
        "home_matches":0,
        "away_matches":0,
        "goal_difference": 0,
        "last_match_date": None,
    }


def average(lst):
    if len(lst) == 0:
        return 0
    return sum(lst) / len(lst)


def get_team(team_name, team_stats):

    if team_name not in team_stats:
        team_stats[team_name] = initialize_team()

    return team_stats[team_name]


def calculate_features(
    home,
    away,
    home_stats,
    away_stats,
    h2h,
    home_position,
    away_position,
    match
):
    # Last 5 H2H results
    recent_h2h = h2h["results"][-5:]

    h2h_home_wins = recent_h2h.count("H")
    h2h_away_wins = recent_h2h.count("A")
    h2h_draws = recent_h2h.count("D")

    h2h_avg_home_goals = average(h2h["home_goals"][-5:])
    h2h_avg_away_goals = average(h2h["away_goals"][-5:])

    if len(recent_h2h) == 0:
        last_h2h = "None"
    else:
        last_h2h = recent_h2h[-1]

    # Days since last match
    if home_stats["last_match_date"] is None:
        home_rest_days = 7
    else:
        home_rest_days = (
            pd.to_datetime(match["Date"]) -
            pd.to_datetime(home_stats["last_match_date"])
        ).days

    if away_stats["last_match_date"] is None:
        away_rest_days = 7
    else:
        away_rest_days = (
            pd.to_datetime(match["Date"]) -
            pd.to_datetime(away_stats["last_match_date"])
        ).days

    return {

        "Date": match["Date"],

        "HomeTeam": home,
        "AwayTeam": away,

        "HomeMatches": home_stats["matches"],
        "AwayMatches": away_stats["matches"],

        "HomeForm3": sum(home_stats["points"][-3:]),
        "HomeForm5": sum(home_stats["points"][-5:]),
        "HomeForm10": sum(home_stats["points"][-10:]),

        "AwayForm3": sum(away_stats["points"][-3:]),
        "AwayForm5": sum(away_stats["points"][-5:]),
        "AwayForm10": sum(away_stats["points"][-10:]),

        "H2HHomeWins": h2h_home_wins,
        "H2HAwayWins": h2h_away_wins,
        "H2HDraws": h2h_draws,

        "H2HAvgHomeGoals": h2h_avg_home_goals,
        "H2HAvgAwayGoals": h2h_avg_away_goals,

        "LastH2H": last_h2h,

        "HomeAvgGoals3":
            average(home_stats["goals_scored"][-3:]),

        "HomeAvgGoals5":
            average(home_stats["goals_scored"][-5:]),

        "HomeAvgGoals10":
            average(home_stats["goals_scored"][-10:]),

       "AwayAvgGoals3":
            average(away_stats["goals_scored"][-3:]),

        "AwayAvgGoals5":
            average(away_stats["goals_scored"][-5:]),

        "AwayAvgGoals10":
            average(away_stats["goals_scored"][-10:]),

        "HomeAvgConceded": average(home_stats["goals_conceded"][-5:]),
        "AwayAvgConceded": average(away_stats["goals_conceded"][-5:]),

        "HomeAvgShots": average(home_stats["shots"][-5:]),
        "AwayAvgShots": average(away_stats["shots"][-5:]),

        "HomeWinRate":
            home_stats["wins"] / home_stats["matches"]
            if home_stats["matches"] else 0,

        "AwayWinRate":
            away_stats["wins"] / away_stats["matches"]
            if away_stats["matches"] else 0,

        "HomeGoalDifference":
            average(home_stats["goals_scored"][-5:])
            - average(home_stats["goals_conceded"][-5:]),

        "AwayGoalDifference":
            average(away_stats["goals_scored"][-5:])
            - average(away_stats["goals_conceded"][-5:]),

        "HomePosition": home_position,
        "AwayPosition": away_position,

        "HomeRestDays": home_rest_days,
        "AwayRestDays": away_rest_days,

        "Result": match["FTR"]
    }


def get_h2h_v2(home, away, h2h_stats):

    key = tuple(sorted([home, away]))

    return h2h_stats.setdefault(key, [])


def update_h2h_v2(home, away, match, h2h_stats):

    history = get_h2h_v2(home, away, h2h_stats)

    if match["FTR"] == "H":
        winner = home

    elif match["FTR"] == "A":
        winner = away

    else:
        winner = None

    history.append({
        "Date": match["Date"],
        "HomeTeam": home,
        "AwayTeam": away,
        "HomeGoals": match["FTHG"],
        "AwayGoals": match["FTAG"],
        "Winner": winner
    })


def calculate_h2h_v2(home, away, h2h_stats):

    history = get_h2h_v2(home, away, h2h_stats)

    recent = history[-5:]

    home_wins = 0
    away_wins = 0
    draws = 0

    home_goals = []
    away_goals = []

    for match in recent:

        if match["Winner"] == home:
            home_wins += 1

        elif match["Winner"] == away:
            away_wins += 1

        else:
            draws += 1

        # Correct goal attribution
        if match["HomeTeam"] == home:

            home_goals.append(match["HomeGoals"])
            away_goals.append(match["AwayGoals"])

        else:

            home_goals.append(match["AwayGoals"])
            away_goals.append(match["HomeGoals"])

    # Most recent head-to-head result
    if not recent:
        last_h2h = "None"

    elif recent[-1]["Winner"] == home:
        last_h2h = "H"

    elif recent[-1]["Winner"] == away:
        last_h2h = "A"

    else:
        last_h2h = "D"

    return {
        "H2HHomeWins": home_wins,
        "H2HAwayWins": away_wins,
        "H2HDraws": draws,

        "H2HAvgHomeGoals":
            np.mean(home_goals) if home_goals else 0,

        "H2HAvgAwayGoals":
            np.mean(away_goals) if away_goals else 0,

        "LastH2H": last_h2h,

        "H2HWinDiff": home_wins - away_wins
    }


def initialize_season_table(teams):

    return {
        team: {
            "matches": 0,
            "points": 0,
            "goals_scored": 0,
            "goals_conceded": 0,
            "goal_difference": 0
        }
        for team in teams
    }


def get_league_positions_v2(season_table):

    sorted_teams = sorted(
        season_table,
        key=lambda team: (
            -season_table[team]["points"],
            -season_table[team]["goal_difference"],
            -season_table[team]["goals_scored"],
            team
        )
    )

    return {
        team: position
        for position, team in enumerate(
            sorted_teams, start=1
        )
    }


def update_season_table_v2(season_table, match):

    home = match["HomeTeam"]
    away = match["AwayTeam"]

    hg = match["FTHG"]
    ag = match["FTAG"]

    home_stats = season_table[home]
    away_stats = season_table[away]

    # Matches played
    home_stats["matches"] += 1
    away_stats["matches"] += 1

    # Goals scored
    home_stats["goals_scored"] += hg
    away_stats["goals_scored"] += ag

    # Goals conceded
    home_stats["goals_conceded"] += ag
    away_stats["goals_conceded"] += hg

    # Goal difference
    home_stats["goal_difference"] += hg - ag
    away_stats["goal_difference"] += ag - hg

    # Points
    if hg > ag:
        home_stats["points"] += 3

    elif ag > hg:
        away_stats["points"] += 3

    else:
        home_stats["points"] += 1
        away_stats["points"] += 1


def update_stats_v2(home_stats, away_stats, match):

    hg = match["FTHG"]
    ag = match["FTAG"]
    hs = match["HS"]
    aws = match["AS"]

    # Matches played
    home_stats["matches"] += 1
    away_stats["matches"] += 1

    # Goals scored and conceded
    home_stats["goals_scored"].append(hg)
    home_stats["goals_conceded"].append(ag)

    away_stats["goals_scored"].append(ag)
    away_stats["goals_conceded"].append(hg)

    # Goal difference
    home_stats["goal_difference"] += hg - ag
    away_stats["goal_difference"] += ag - hg

    # Shots
    home_stats["shots"].append(hs)
    away_stats["shots"].append(aws)

    # Home-specific statistics
    home_stats["home_matches"] += 1
    home_stats["home_goals"].append(hg)
    home_stats["home_shots"].append(hs)

    # Away-specific statistics
    away_stats["away_matches"] += 1
    away_stats["away_goals"].append(ag)
    away_stats["away_shots"].append(aws)

    # Last match date
    home_stats["last_match_date"] = match["Date"]
    away_stats["last_match_date"] = match["Date"]

    # Match result
    if match["FTR"] == "H":

        home_stats["wins"] += 1
        home_stats["home_wins"] += 1
        away_stats["losses"] += 1

        home_stats["points"].append(3)
        away_stats["points"].append(0)

    elif match["FTR"] == "A":

        away_stats["wins"] += 1
        away_stats["away_wins"] += 1
        home_stats["losses"] += 1

        away_stats["points"].append(3)
        home_stats["points"].append(0)

    elif match["FTR"] == "D":

        home_stats["draws"] += 1
        away_stats["draws"] += 1

        home_stats["points"].append(1)
        away_stats["points"].append(1)


def calculate_features_v2(
    home,
    away,
    home_stats,
    away_stats,
    h2h_stats,
    home_position,
    away_position,
    match
):

    # Empty legacy H2H structure
    empty_h2h = {
        "results": [],
        "home_goals": [],
        "away_goals": []
    }

    # Reuse original feature calculation
    feature = calculate_features(
        home,
        away,
        home_stats,
        away_stats,
        empty_h2h,
        home_position,
        away_position,
        match
    )

    # Replace old H2H features
    corrected_h2h = calculate_h2h_v2(
        home,
        away,
        h2h_stats
    )

    feature.update(corrected_h2h)

    feature["Season"] = match["Season"]

    return feature


def add_differential_features(df):

    df = df.copy()

    df["FormDiff3"] = df["HomeForm3"] - df["AwayForm3"]

    df["FormDiff5"] = df["HomeForm5"] - df["AwayForm5"]

    df["FormDiff10"] = df["HomeForm10"] - df["AwayForm10"]

    df["GoalAvgDiff3"] = (
        df["HomeAvgGoals3"] - df["AwayAvgGoals3"]
    )

    df["GoalAvgDiff5"] = (
        df["HomeAvgGoals5"] - df["AwayAvgGoals5"]
    )

    df["GoalAvgDiff10"] = (
        df["HomeAvgGoals10"] - df["AwayAvgGoals10"]
    )

    df["ConcededDiff"] = (
        df["AwayAvgConceded"] - df["HomeAvgConceded"]
    )

    df["ShotsDiff"] = (
        df["HomeAvgShots"] - df["AwayAvgShots"]
    )

    df["WinRateDiff"] = (
        df["HomeWinRate"] - df["AwayWinRate"]
    )

    df["PositionDiff"] = (
        df["AwayPosition"] - df["HomePosition"]
    )

    df["RestDiff"] = (
        df["HomeRestDays"] - df["AwayRestDays"]
    )

    df["H2HWinDiff"] = (
        df["H2HHomeWins"] - df["H2HAwayWins"]
    )

    return df


def reconstruct_history(history, prediction_date, season,
                        season_teams=None):

    prediction_date = pd.Timestamp(prediction_date)

    history = history.copy()
    history["Date"] = pd.to_datetime(history["Date"])

    historical_matches = history[
        (history["Date"] < prediction_date)
        & history["FTR"].isin(["H", "D", "A"])
    ].sort_values("Date", kind="stable")

    team_stats = {}
    h2h_stats = {}

    if season_teams is None:

        season_matches = history[
            history["Season"] == season
        ]

        season_teams = sorted(
            set(season_matches["HomeTeam"])
            | set(season_matches["AwayTeam"])
        )

    if not season_teams:
        raise ValueError("Season teams are unavailable")

    season_table = initialize_season_table(season_teams)

    for _, match in historical_matches.iterrows():

        home = match["HomeTeam"]
        away = match["AwayTeam"]

        home_stats = get_team(home, team_stats)
        away_stats = get_team(away, team_stats)

        update_stats_v2(
            home_stats,
            away_stats,
            match
        )

        update_h2h_v2(
            home,
            away,
            match,
            h2h_stats
        )

        if match["Season"] == season:

            update_season_table_v2(
                season_table,
                match
            )

    positions = get_league_positions_v2(
        season_table
    )

    return {
        "team_stats": team_stats,
        "h2h_stats": h2h_stats,
        "season_table": season_table,
        "positions": positions
    }
