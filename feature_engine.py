"""Football Match Predictor V3 - Feature Engine."""

import numpy as np

import pandas as pd

import time

from collections import deque

from scipy.stats import poisson

from src import feature_engine



DEFAULT_AWAY_GOALS = 1.2

DEFAULT_HOME_GOALS = 1.5

HOME_ADVANTAGE = 65

INITIAL_ELO = 1500

K_FACTOR = 20

PRIOR_MATCHES = 5

RATING_WINDOW = 10

SEASON_REGRESSION = 0.15

feature_columns_v2 = ['HomeMatches', 'AwayMatches', 'HomeForm3', 'HomeForm5', 'HomeForm10', 'AwayForm3', 'AwayForm5', 'AwayForm10', 'H2HHomeWins', 'H2HAwayWins', 'H2HDraws', 'H2HAvgHomeGoals', 'H2HAvgAwayGoals', 'LastH2H', 'HomeAvgGoals3', 'HomeAvgGoals5', 'HomeAvgGoals10', 'AwayAvgGoals3', 'AwayAvgGoals5', 'AwayAvgGoals10', 'HomeAvgConceded', 'AwayAvgConceded', 'HomeAvgShots', 'AwayAvgShots', 'HomeWinRate', 'AwayWinRate', 'HomeGoalDifference', 'AwayGoalDifference', 'HomePosition', 'AwayPosition', 'HomeRestDays', 'AwayRestDays', 'FormDiff3', 'FormDiff5', 'FormDiff10', 'GoalAvgDiff3', 'GoalAvgDiff5', 'GoalAvgDiff10', 'ConcededDiff', 'ShotsDiff', 'WinRateDiff', 'PositionDiff', 'RestDiff', 'H2HWinDiff']

v3_inference_config = {'version': '3.0', 'feature_columns': ['HomeMatches', 'AwayMatches', 'HomeForm3', 'HomeForm5', 'HomeForm10', 'AwayForm3', 'AwayForm5', 'AwayForm10', 'H2HHomeWins', 'H2HAwayWins', 'H2HDraws', 'H2HAvgHomeGoals', 'H2HAvgAwayGoals', 'LastH2H', 'HomeAvgGoals3', 'HomeAvgGoals5', 'HomeAvgGoals10', 'AwayAvgGoals3', 'AwayAvgGoals5', 'AwayAvgGoals10', 'HomeAvgConceded', 'AwayAvgConceded', 'HomeAvgShots', 'AwayAvgShots', 'HomeWinRate', 'AwayWinRate', 'HomeGoalDifference', 'AwayGoalDifference', 'HomePosition', 'AwayPosition', 'HomeRestDays', 'AwayRestDays', 'FormDiff3', 'FormDiff5', 'FormDiff10', 'GoalAvgDiff3', 'GoalAvgDiff5', 'GoalAvgDiff10', 'ConcededDiff', 'ShotsDiff', 'WinRateDiff', 'PositionDiff', 'RestDiff', 'H2HWinDiff', 'HomeElo', 'AwayElo', 'EloDiff', 'AdjustedEloDiff', 'AbsEloDiff', 'EloExpectedHome', 'EloExpectedAway', 'HomeVenueMatches', 'AwayVenueMatches', 'HomeVenueForm5', 'AwayVenueForm5', 'HomeVenueAvgGoals5', 'AwayVenueAvgGoals5', 'HomeVenueAvgConceded5', 'AwayVenueAvgConceded5', 'HomeVenueWinRate5', 'AwayVenueWinRate5', 'HomeVenueAvgShots5', 'AwayVenueAvgShots5', 'HomeAttackStrength', 'HomeDefenceWeakness', 'AwayAttackStrength', 'AwayDefenceWeakness', 'AttackStrengthDiff', 'DefenceStrengthDiff', 'LeagueAvgHomeGoals', 'LeagueAvgAwayGoals', 'ExpectedHomeGoals', 'ExpectedAwayGoals', 'ExpectedGoalDiff', 'ExpectedTotalGoals', 'HomeAdjustedForm3', 'AwayAdjustedForm3', 'AdjustedFormDiff3', 'HomeAdjustedForm5', 'AwayAdjustedForm5', 'AdjustedFormDiff5', 'HomeAdjustedForm10', 'AwayAdjustedForm10', 'AdjustedFormDiff10', 'PoissonHomeWin', 'PoissonDraw', 'PoissonAwayWin', 'PoissonOver15', 'PoissonOver25', 'PoissonOver35', 'PoissonBTTS', 'PoissonHomeCleanSheet', 'PoissonAwayCleanSheet', 'PoissonMostLikelyHomeGoals', 'PoissonMostLikelyAwayGoals', 'PoissonMostLikelyScoreProb'], 'class_order': ['A', 'D', 'H'], 'model_weights': {'V3 - Extra Trees': 0.7863342129385238, 'V3 - Balanced Random Forest': 0.2136657870614762}, 'temperature': 0.9761837675077202, 'draw_weight': 1.35, 'calibrated_draw_weight': 1.3599206186234618, 'default_calibration': False}



live_history = None


def configure_feature_history_v3(history):

    global live_history

    if not isinstance(history, pd.DataFrame):
        raise TypeError(
            "Historical data must be a DataFrame."
        )

    if history.empty:
        raise ValueError(
            "Historical database is empty."
        )

    live_history = history.copy(deep=True)



def average(lst):
    if len(lst) == 0:
        return 0
    return sum(lst) / len(lst)


def calculate_adjusted_features(
    home,
    away,
    adjusted_stats
):

    home_stats = get_adjusted_team(
        home, adjusted_stats
    )

    away_stats = get_adjusted_team(
        away, adjusted_stats
    )

    features = {}

    for n in [3, 5, 10]:

        home_form = calculate_adjusted_form(
            home_stats, n
        )

        away_form = calculate_adjusted_form(
            away_stats, n
        )

        features[f"HomeAdjustedForm{n}"] = home_form

        features[f"AwayAdjustedForm{n}"] = away_form

        features[f"AdjustedFormDiff{n}"] = (
            home_form - away_form
        )

    return features


def calculate_adjusted_form(team_stats, n):

    history = list(team_stats["performance"])

    if not history:
        return 0.0

    return float(np.mean(history[-n:]))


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


def calculate_poisson_features(
    expected_home_goals,
    expected_away_goals,
    max_goals=10
):

    home_lambda = float(expected_home_goals)
    away_lambda = float(expected_away_goals)

    if not np.isfinite([home_lambda, away_lambda]).all():
        raise ValueError("Expected goals must be finite.")

    if min(home_lambda, away_lambda) < 0:
        raise ValueError("Expected goals cannot be negative.")

    # Dynamically cover the probability distribution
    max_goals = max(
        max_goals,
        int(poisson.ppf(1 - 1e-10, home_lambda)),
        int(poisson.ppf(1 - 1e-10, away_lambda))
    )

    goals = np.arange(max_goals + 1)

    home_probs = poisson.pmf(goals, home_lambda)
    away_probs = poisson.pmf(goals, away_lambda)

    # Joint scoreline probability matrix
    score_matrix = np.outer(home_probs, away_probs)

    # Normalize negligible truncated probability
    score_matrix /= score_matrix.sum()

    # Match outcome probabilities
    home_win = np.tril(score_matrix, -1).sum()
    draw = np.trace(score_matrix)
    away_win = np.triu(score_matrix, 1).sum()

    # Total goals matrix
    total_goals = goals[:, None] + goals[None, :]

    over_15 = score_matrix[total_goals >= 2].sum()
    over_25 = score_matrix[total_goals >= 3].sum()
    over_35 = score_matrix[total_goals >= 4].sum()

    # Both teams to score
    btts = score_matrix[1:, 1:].sum()

    # Clean sheet probabilities
    home_clean_sheet = score_matrix[:, 0].sum()
    away_clean_sheet = score_matrix[0, :].sum()

    # Most probable scoreline
    best_home, best_away = np.unravel_index(
        np.argmax(score_matrix),
        score_matrix.shape
    )

    return {
        "PoissonHomeWin": float(home_win),
        "PoissonDraw": float(draw),
        "PoissonAwayWin": float(away_win),
        "PoissonOver15": float(over_15),
        "PoissonOver25": float(over_25),
        "PoissonOver35": float(over_35),
        "PoissonBTTS": float(btts),
        "PoissonHomeCleanSheet": float(home_clean_sheet),
        "PoissonAwayCleanSheet": float(away_clean_sheet),
        "PoissonMostLikelyHomeGoals": int(best_home),
        "PoissonMostLikelyAwayGoals": int(best_away),
        "PoissonMostLikelyScoreProb": float(
            score_matrix[best_home, best_away]
        )
    }


def calculate_strength_features(
    home,
    away,
    strength_stats,
    league_stats
):

    h = get_strength_team(home, strength_stats)
    a = get_strength_team(away, strength_stats)

    matches = league_stats["matches"]

    league_home_avg = (
        league_stats["home_goals"]
        + PRIOR_MATCHES * DEFAULT_HOME_GOALS
    ) / (matches + PRIOR_MATCHES)

    league_away_avg = (
        league_stats["away_goals"]
        + PRIOR_MATCHES * DEFAULT_AWAY_GOALS
    ) / (matches + PRIOR_MATCHES)

    # Home attacking strength

    home_attack = smoothed_average(
        h["home_scored"],
        league_home_avg
    ) / league_home_avg

    # Home defensive weakness

    home_defence = smoothed_average(
        h["home_conceded"],
        league_away_avg
    ) / league_away_avg

    # Away attacking strength

    away_attack = smoothed_average(
        a["away_scored"],
        league_away_avg
    ) / league_away_avg

    # Away defensive weakness

    away_defence = smoothed_average(
        a["away_conceded"],
        league_home_avg
    ) / league_home_avg

    # Estimated scoring rates

    expected_home = (
        home_attack
        * away_defence
        * league_home_avg
    )

    expected_away = (
        away_attack
        * home_defence
        * league_away_avg
    )

    return {
        "HomeAttackStrength": home_attack,
        "HomeDefenceWeakness": home_defence,
        "AwayAttackStrength": away_attack,
        "AwayDefenceWeakness": away_defence,

        "AttackStrengthDiff":
            home_attack - away_attack,

        "DefenceStrengthDiff":
            away_defence - home_defence,

        "LeagueAvgHomeGoals": league_home_avg,
        "LeagueAvgAwayGoals": league_away_avg,

        "ExpectedHomeGoals": expected_home,
        "ExpectedAwayGoals": expected_away,

        "ExpectedGoalDiff":
            expected_home - expected_away,

        "ExpectedTotalGoals":
            expected_home + expected_away
    }


def calculate_venue_features(home, away, venue_stats):

    home_data = get_venue_team(
        home, venue_stats
    )["home"]

    away_data = get_venue_team(
        away, venue_stats
    )["away"]

    features = {
        "HomeVenueMatches": len(home_data["points"]),

        "AwayVenueMatches": len(away_data["points"]),

        "HomeVenueForm5": sum(home_data["points"][-5:]),

        "AwayVenueForm5": sum(away_data["points"][-5:]),

        "HomeVenueAvgGoals5": venue_average(
            home_data["goals_scored"]
        ),

        "AwayVenueAvgGoals5": venue_average(
            away_data["goals_scored"]
        ),

        "HomeVenueAvgConceded5": venue_average(
            home_data["goals_conceded"]
        ),

        "AwayVenueAvgConceded5": venue_average(
            away_data["goals_conceded"]
        ),

        "HomeVenueWinRate5": venue_average(
            home_data["wins"]
        ),

        "AwayVenueWinRate5": venue_average(
            away_data["wins"]
        ),

        "HomeVenueAvgShots5": venue_average(
            home_data["shots"]
        ),

        "AwayVenueAvgShots5": venue_average(
            away_data["shots"]
        )
    }

    return features


def expected_score(home_elo, away_elo):

    adjusted_home_elo = (
        home_elo + HOME_ADVANTAGE
    )

    return 1 / (
        1 + 10 ** (
            (away_elo - adjusted_home_elo) / 400
        )
    )


def generate_match_features_v3(
    home,
    away,
    match_date,
    season="2026/27",
    history=None,
    season_teams=None
):

    if history is None:
        history = live_history

    match_date = pd.Timestamp(match_date).normalize()

    history = history.copy()

    history["Date"] = pd.to_datetime(
        history["Date"]
    ).dt.normalize()

    history = history[
        history["FTR"].isin(["H", "D", "A"])
    ].copy()

    if home == away:
        raise ValueError("Home and away teams must be different.")

    # Obtain season participants

    if season_teams is None:

        season_history = history[
            history["Season"] == season
        ]

        season_teams = sorted(
            set(season_history["HomeTeam"])
            | set(season_history["AwayTeam"])
        )

    if home not in season_teams or away not in season_teams:
        raise ValueError("Team not found in season participants.")

    # Strict pre-match history

    prior_history = history[
        history["Date"] < match_date
    ].copy()

    # ======================================
    # 1. BASE V2 FEATURES
    # ======================================

    state = feature_engine.reconstruct_history(
        history=prior_history,
        prediction_date=match_date,
        season=season,
        season_teams=season_teams
    )

    team_stats = state["team_stats"]
    h2h_stats = state["h2h_stats"]
    season_table = state["season_table"]

    positions = get_league_positions_v2(
        season_table
    )

    home_stats = get_team(
        home,
        team_stats
    )

    away_stats = get_team(
        away,
        team_stats
    )

    fixture = {
        "Date": match_date,
        "Season": season,
        "HomeTeam": home,
        "AwayTeam": away,
        "FTR": None
    }

    base_features = calculate_features_v2(
        home,
        away,
        home_stats,
        away_stats,
        h2h_stats,
        positions[home],
        positions[away],
        fixture
    )

    base_df = pd.DataFrame([base_features])

    base_df = feature_engine.add_differential_features(
        base_df
    )

    features = base_df[
        list(feature_columns_v2)
    ].iloc[0].to_dict()

    # ======================================
    # 2. RECONSTRUCT ADVANCED STATE
    # ======================================

    advanced = reconstruct_advanced_history_v3(
        history,
        match_date,
        season
    )

    # ======================================
    # 3. ELO FEATURES
    # ======================================

    ratings = advanced["ratings"]

    home_elo = get_elo(home, ratings)
    away_elo = get_elo(away, ratings)

    elo_diff = home_elo - away_elo

    expected_home = expected_score(
        home_elo,
        away_elo
    )

    features.update({

        "HomeElo": home_elo,

        "AwayElo": away_elo,

        "EloDiff": elo_diff,

        "AdjustedEloDiff": (
            elo_diff + HOME_ADVANTAGE
        ),

        "AbsEloDiff": abs(elo_diff),

        "EloExpectedHome": expected_home,

        "EloExpectedAway": 1 - expected_home
    })

    # ======================================
    # 4. VENUE FEATURES
    # ======================================

    features.update(
        calculate_venue_features(
            home,
            away,
            advanced["venue_stats"]
        )
    )

    # ======================================
    # 5. ATTACK AND DEFENCE STRENGTH
    # ======================================

    strength_features = calculate_strength_features(
        home,
        away,
        advanced["strength_stats"],
        advanced["league_strength"]
    )

    features.update(strength_features)

    # ======================================
    # 6. OPPONENT-ADJUSTED FORM
    # ======================================

    features.update(
        calculate_adjusted_features(
            home,
            away,
            advanced["adjusted_stats"]
        )
    )

    # ======================================
    # 7. POISSON FEATURES
    # ======================================

    features.update(
        calculate_poisson_features(
            strength_features["ExpectedHomeGoals"],
            strength_features["ExpectedAwayGoals"]
        )
    )

    # ======================================
    # 8. FINAL FEATURE VALIDATION
    # ======================================

    feature_df = pd.DataFrame([features])

    required_columns = list(
        v3_inference_config["feature_columns"]
    )

    missing = [
        col for col in required_columns
        if col not in feature_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing V3 features: {missing}"
        )

    feature_df = feature_df[required_columns]

    assert feature_df.shape == (1, 96)

    assert feature_df.isna().sum().sum() == 0

    assert list(feature_df.columns) == required_columns

    return feature_df


def generate_refreshed_features_v3(
    refresh_result,
    number_of_matches=10
):

    start_time = time.time()

    history = refresh_result["history"].copy()

    season = refresh_result["report"]["Season"]

    fixtures = refresh_result["fixtures"].copy()

    # Revalidate upcoming fixtures before inference

    upcoming = refresh_result["upcoming"].copy()

    upcoming["KickoffUTC"] = pd.to_datetime(
        upcoming["KickoffUTC"],
        format="mixed",
        utc=True,
        errors="raise"
    )

    current_utc = pd.Timestamp.now(tz="UTC")

    upcoming = (
        upcoming[
            upcoming["Status"].isin(
                ["TIMED", "SCHEDULED"]
            )
            & (upcoming["KickoffUTC"] > current_utc)
        ]
        .sort_values("KickoffUTC")
        .head(number_of_matches)
        .copy()
        .reset_index(drop=True)
    )

    season_teams = sorted(
        set(fixtures["HomeTeam"])
        | set(fixtures["AwayTeam"])
    )

    print("V3 REFRESHED FEATURE GENERATION")
    print("=" * 60)

    print("Historical matches:", len(history))
    print("Latest history:", history["Date"].max())
    print("Season:", season)
    print("Season teams:", len(season_teams))
    print("Fixtures selected:", len(upcoming))

    if upcoming.empty:
        raise ValueError("No upcoming fixtures available.")

    feature_records = []

    for i, fixture in upcoming.iterrows():

        home = fixture["HomeTeam"]
        away = fixture["AwayTeam"]
        match_date = fixture["Date"]

        features = generate_match_features_v3(
            home=home,
            away=away,
            match_date=match_date,
            season=season,
            history=history,
            season_teams=season_teams
        )

        if isinstance(features, pd.DataFrame):

            assert len(features) == 1

            features = features.iloc[0].to_dict()

        elif isinstance(features, pd.Series):

            features = features.to_dict()

        feature_records.append(features)

        print(
            f"[{i + 1}/{len(upcoming)}] "
            f"{home} vs {away}"
        )

    feature_df = pd.DataFrame(feature_records)

    required_features = list(
        v3_inference_config["feature_columns"]
    )

    missing_columns = [
        col for col in required_features
        if col not in feature_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing features: {missing_columns}"
        )

    feature_matrix = feature_df[
        required_features
    ].copy()

    # Validation

    assert len(feature_matrix) == len(upcoming)

    assert feature_matrix.shape[1] == 96

    assert feature_matrix.isna().sum().sum() == 0


    # Validate numerical features only

    numeric_features = feature_matrix.select_dtypes(
        include=[np.number]
    )

    categorical_features = feature_matrix.select_dtypes(
        exclude=[np.number]
    )

    assert np.isfinite(
        numeric_features.to_numpy(dtype=float)
    ).all(), "Invalid numerical values detected."

    print(
        "Numerical features:",
        numeric_features.shape[1]
    )

    print(
        "Categorical features:",
        categorical_features.shape[1]
    )

    print(
        "Categorical columns:",
        categorical_features.columns.tolist()
    )


    assert list(feature_matrix.columns) == required_features

    print("\nFEATURE RECONSTRUCTION REPORT")
    print("=" * 60)

    print("Fixtures:", len(upcoming))
    print("Features:", feature_matrix.shape[1])
    print("Feature matrix:", feature_matrix.shape)
    print("Missing values:", feature_matrix.isna().sum().sum())
    print("Feature order valid: True")

    print(
        "Execution time:",
        round(time.time() - start_time, 2),
        "seconds"
    )

    print("\nREFRESHED FEATURE GENERATION SUCCESSFUL!")

    return {
        "fixtures": upcoming,
        "features": feature_matrix,
        "history_date": history["Date"].max(),
        "season": season
    }


def get_adjusted_team(team, adjusted_stats):

    if team not in adjusted_stats:

        adjusted_stats[team] = (
            initialize_adjusted_team()
        )

    return adjusted_stats[team]


def get_elo(team, ratings):

    if team not in ratings:
        ratings[team] = INITIAL_ELO

    return ratings[team]


def get_h2h_v2(home, away, h2h_stats):

    key = tuple(sorted([home, away]))

    return h2h_stats.setdefault(key, [])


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


def get_strength_team(team, strength_stats):

    if team not in strength_stats:

        strength_stats[team] = initialize_strength_team()

    return strength_stats[team]


def get_team(team_name, team_stats):

    if team_name not in team_stats:
        team_stats[team_name] = initialize_team()

    return team_stats[team_name]


def get_venue_team(team, venue_stats):

    if team not in venue_stats:

        venue_stats[team] = initialize_venue_stats()

    return venue_stats[team]


def initialize_adjusted_team():

    return {
        "performance": deque(maxlen=10)
    }


def initialize_league_strength():

    return {
        "matches": 0,
        "home_goals": 0,
        "away_goals": 0
    }


def initialize_strength_team():

    return {
        "home_scored": deque(maxlen=RATING_WINDOW),
        "home_conceded": deque(maxlen=RATING_WINDOW),
        "away_scored": deque(maxlen=RATING_WINDOW),
        "away_conceded": deque(maxlen=RATING_WINDOW)
    }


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


def initialize_venue_stats():

    return {
        "home": {
            "points": [],
            "goals_scored": [],
            "goals_conceded": [],
            "shots": [],
            "wins": []
        },

        "away": {
            "points": [],
            "goals_scored": [],
            "goals_conceded": [],
            "shots": [],
            "wins": []
        }
    }


def reconstruct_advanced_history_v3(history, prediction_date, season):

    prediction_date = pd.Timestamp(prediction_date).normalize()

    history = history.copy()

    history["Date"] = pd.to_datetime(
        history["Date"]
    ).dt.normalize()

    history = history[
        (history["Date"] < prediction_date)
        & history["FTR"].isin(["H", "D", "A"])
    ].sort_values("Date", kind="stable")

    # Initialize all feature engines

    ratings = {}
    venue_state = {}
    strength_state = {}
    adjusted_state = {}

    league_state = initialize_league_strength()

    previous_season = None

    for historical_season, season_matches in history.groupby(
        "Season", sort=True
    ):

        # Elo regression at season transition

        if previous_season is not None:
            regress_elo(ratings)

        for date, daily_matches in season_matches.groupby(
            "Date", sort=True
        ):

            daily_expectations = []

            # PHASE 1: Pre-match Elo expectations

            for _, match in daily_matches.iterrows():

                home = match["HomeTeam"]
                away = match["AwayTeam"]

                home_elo = get_elo(home, ratings)
                away_elo = get_elo(away, ratings)

                expected_home = expected_score(
                    home_elo,
                    away_elo
                )

                daily_expectations.append(
                    (
                        match,
                        expected_home,
                        1 - expected_home
                    )
                )

            # PHASE 2: Update completed match statistics

            for match, expected_home, expected_away in daily_expectations:

                home = match["HomeTeam"]
                away = match["AwayTeam"]
                result = match["FTR"]

                update_elo(
                    home,
                    away,
                    result,
                    ratings
                )

                update_venue_stats(
                    match,
                    venue_state
                )

                update_strength_stats(
                    match,
                    strength_state,
                    league_state
                )

                update_adjusted_stats(
                    home,
                    away,
                    result,
                    expected_home,
                    expected_away,
                    adjusted_state
                )

        previous_season = historical_season

    # Handle the first fixture of a new season

    if previous_season is not None and previous_season != season:
        regress_elo(ratings)

    return {
        "ratings": ratings,
        "venue_stats": venue_state,
        "strength_stats": strength_state,
        "league_strength": league_state,
        "adjusted_stats": adjusted_state,
        "history_matches": len(history)
    }


def regress_elo(ratings):

    for team in ratings:

        ratings[team] = (
            ratings[team]
            + SEASON_REGRESSION
            * (INITIAL_ELO - ratings[team])
        )

    return ratings


def smoothed_average(values, prior):

    return (
        sum(values) + PRIOR_MATCHES * prior
    ) / (
        len(values) + PRIOR_MATCHES
    )


def update_adjusted_stats(
    home,
    away,
    result,
    expected_home,
    expected_away,
    adjusted_stats
):

    result_map = {
        "H": 1.0,
        "D": 0.5,
        "A": 0.0
    }

    actual_home = result_map[result]

    actual_away = 1.0 - actual_home

    home_performance = (
        actual_home - expected_home
    )

    away_performance = (
        actual_away - expected_away
    )

    home_stats = get_adjusted_team(
        home, adjusted_stats
    )

    away_stats = get_adjusted_team(
        away, adjusted_stats
    )

    home_stats["performance"].append(
        home_performance
    )

    away_stats["performance"].append(
        away_performance
    )


def update_elo(home, away, result, ratings):

    home_elo = get_elo(home, ratings)
    away_elo = get_elo(away, ratings)

    expected_home = expected_score(
        home_elo,
        away_elo
    )

    if result == "H":
        actual_home = 1

    elif result == "D":
        actual_home = 0.5

    elif result == "A":
        actual_home = 0

    else:
        raise ValueError("Invalid match result")

    change = K_FACTOR * (
        actual_home - expected_home
    )

    ratings[home] = home_elo + change
    ratings[away] = away_elo - change

    return ratings


def update_strength_stats(
    match,
    strength_stats,
    league_stats
):

    home = match["HomeTeam"]
    away = match["AwayTeam"]

    hg = float(match["FTHG"])
    ag = float(match["FTAG"])

    if not np.isfinite([hg, ag]).all():
        raise ValueError("Invalid match goals")

    if hg < 0 or ag < 0:
        raise ValueError("Negative match goals")

    h = get_strength_team(home, strength_stats)
    a = get_strength_team(away, strength_stats)

    # Home team performance

    h["home_scored"].append(hg)
    h["home_conceded"].append(ag)

    # Away team performance

    a["away_scored"].append(ag)
    a["away_conceded"].append(hg)

    # Update league statistics

    league_stats["matches"] += 1
    league_stats["home_goals"] += hg
    league_stats["away_goals"] += ag


def update_venue_stats(match, venue_stats):

    home = match["HomeTeam"]
    away = match["AwayTeam"]

    hg = match["FTHG"]
    ag = match["FTAG"]

    result = match["FTR"]

    home_data = get_venue_team(
        home, venue_stats
    )["home"]

    away_data = get_venue_team(
        away, venue_stats
    )["away"]

    if result == "H":

        home_points = 3
        away_points = 0

    elif result == "A":

        home_points = 0
        away_points = 3

    elif result == "D":

        home_points = 1
        away_points = 1

    else:

        raise ValueError("Invalid match result")

    home_data["points"].append(home_points)
    away_data["points"].append(away_points)

    home_data["goals_scored"].append(hg)
    away_data["goals_scored"].append(ag)

    home_data["goals_conceded"].append(ag)
    away_data["goals_conceded"].append(hg)

    home_data["shots"].append(match["HS"])
    away_data["shots"].append(match["AS"])

    home_data["wins"].append(int(result == "H"))
    away_data["wins"].append(int(result == "A"))


def venue_average(values, n=5):

    recent = values[-n:]

    return sum(recent) / len(recent) if recent else 0
