
# ============================================================
# PITCHIQ — FOOTBALL INTELLIGENCE
# Football Match Predictor V3
# ============================================================

import os
import threading
from math import exp, factorial
from urllib.parse import urlsplit
from datetime import datetime, timezone, timedelta
from html import escape

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from dotenv import load_dotenv

import data_engine
import workflow

load_dotenv()


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PitchIQ | Football Intelligence",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background: #090e17;
    color: #edf2f7;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #0d1421;
    border-right: 1px solid #223044;
}

[data-testid="stMetric"] {
    background: #121c2b;
    border: 1px solid #223044;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #36e69a;
    font-weight: 700;
}

div.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    min-height: 44px;
}

div.stButton > button[kind="primary"] {
    background: #36e69a;
    color: #07130e;
    border: none;
}

.hero {
    background: linear-gradient(
        115deg, #142b28, #121c2b 65%, #101827
    );
    border: 1px solid #26443d;
    border-radius: 18px;
    padding: 32px;
    margin-bottom: 24px;
}

.hero-title {
    font-size: 38px;
    font-weight: 800;
    letter-spacing: -1.5px;
    color: #36e69a;
}

.hero-subtitle {
    font-size: 15px;
    color: #a8b5c7;
    margin-top: 8px;
}

.match-card {
    background: #121c2b;
    border: 1px solid #263345;
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 16px;
}

.match-card:hover {
    border-color: #36e69a;
}

.match-teams {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    font-size: 18px;
    font-weight: 700;
    margin: 14px 0;
}

.score {
    font-size: 28px;
    color: #36e69a;
    font-weight: 800;
    white-space: nowrap;
}

.probability-bar {
    display: flex;
    height: 9px;
    border-radius: 10px;
    overflow: hidden;
    margin: 18px 0 8px;
}

.probability-labels {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    color: #a8b5c7;
}

.match-footer {
    display: flex;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 20px;
    padding-top: 14px;
    border-top: 1px solid #263345;
    font-size: 12px;
    color: #a8b5c7;
}

.small-label {
    color: #8da0b5;
    font-size: 11px;
    letter-spacing: 1.2px;
    font-weight: 600;
}

.footer {
    text-align: center;
    padding: 28px;
    color: #718096;
    font-size: 12px;
}


/* PitchIQ premium visual system */
.stApp {background: radial-gradient(ellipse at 85% 0%, #10262d 0%, #08121d 35%, #080f19 75%);}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1600px; padding-top: 2rem; padding-left: 2.2rem; padding-right: 2.2rem;}
[data-testid="stSidebar"] {background: linear-gradient(155deg,#0b2229,#0a1521 55%,#0b2528); border-right:1px solid #23434a;}
[data-testid="stSidebar"] [role="radiogroup"] {gap:5px;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding:9px 12px; border-radius:9px; border:1px solid transparent; transition:background .2s;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:#15333b;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background:linear-gradient(90deg,#075b46,#123e36); border-color:#25b98d;}
.brand {display:flex;align-items:center;gap:10px;font-size:30px;font-weight:850;letter-spacing:-1.5px;color:#f1f7fa;margin:4px 0 3px;}
.brand-icon {color:#45f5b4;font-size:29px;}
.brand-accent {color:#36e69a;}
.brand-sub {font-size:10px;letter-spacing:1.6px;color:#a4b8c6;}
[data-testid="stMetric"] {background:linear-gradient(145deg,#14262f,#0e1b26 75%);border:1px solid #29434b;border-radius:14px;padding:17px 19px;min-height:106px;box-shadow:0 6px 20px #0002;}
[data-testid="stMetricValue"] {color:#36efaa;font-size:clamp(1.35rem,2.2vw,2rem);letter-spacing:-.6px;}
[data-testid="stMetricLabel"] {color:#c1cfd9;}
div.stButton > button[kind="primary"] {background:linear-gradient(180deg,#57f5b6,#0eb77f);box-shadow:0 4px 20px #14c68b22;color:#042218;border:1px solid #56e7b1;}
div.stButton > button[kind="primary"]:hover {color:#031b13; border-color:#a1f9d7;}
.hero {position:relative;overflow:hidden;isolation:isolate;background:linear-gradient(110deg,#0c352d,#0b2529 55%,#0d222d);border:1px solid #235f53;padding:30px 32px;border-radius:15px;margin-bottom:20px;}
.hero:after {content:"";position:absolute;z-index:-1;right:-35px;top:-50px;width:42%;height:260px;opacity:.42;background:repeating-linear-gradient(90deg,transparent 0 42px,#28d6a014 43px 84px),radial-gradient(ellipse at 60% 40%,#1bbf9e55,transparent 65%);transform:perspective(260px) rotateY(-20deg) rotateZ(-12deg);border:2px solid #4ce3b577;border-radius:25px;}
.hero-title {color:#f3f8fa;font-size:clamp(27px,3.1vw,45px);line-height:1.13;margin:12px 0;letter-spacing:-1.6px;}
.hero-title span {color:#36efaa;}
.hero-subtitle {max-width:850px;color:#c1d0dc;}
.hero-meta {display:flex;flex-wrap:wrap;gap:8px;margin-top:18px;}
.hero-chip {border:1px solid #306a5c;background:#0c302b;color:#a8e5ce;border-radius:6px;padding:4px 9px;font-size:11px;font-weight:600;letter-spacing:.4px;}
.match-card {background:linear-gradient(145deg,#14252e,#0d1924);border:1px solid #304750;border-radius:14px;padding:16px 19px;margin-bottom:6px;box-shadow:0 5px 18px #0002;transition:border-color .2s;}
.match-card:hover {border-color:#38d7a1;}
.match-top {display:flex;justify-content:space-between;gap:8px;align-items:center;flex-wrap:wrap;}
.match-date {font-size:11px;color:#b8c8d4;}
.match-teams {display:grid;grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);gap:10px;margin:17px 0 12px;}
.team {display:flex;align-items:center;gap:9px;min-width:0;font-size:15px;line-height:1.3;overflow-wrap:anywhere;}
.team.away {justify-content:flex-end;text-align:right;}
.club-crest {width:40px;height:40px;flex:0 0 40px;border-radius:9px;background:#1d3542;display:grid;place-items:center;position:relative;color:#a8e5ce;font-size:12px;overflow:hidden;}
.club-crest img {position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#14252e;}
.score-box {text-align:center;}
.score {display:block;background:#10382f;border:1px solid #26634e;border-radius:8px;padding:3px 12px;font-size:26px;color:#67f3c0;line-height:1.3;}
.score-label {display:block;color:#9cb3c0;font-size:9px;letter-spacing:.5px;margin-top:4px;}
.probability-bar {height:9px;margin:10px 0 7px;}
.probability-labels {gap:5px;font-size:11px;color:#d1dde4;}
.probability-labels span {display:flex;align-items:center;gap:5px;}
.dot {width:8px;height:8px;border-radius:2px;display:inline-block;}
.match-footer {margin-top:12px;padding-top:11px;border-color:#2b424b;font-size:11px;gap:7px;}
.match-footer strong {color:#69efbc;font-weight:700;}
[data-testid="stPlotlyChart"] {border:1px solid #29434b;border-radius:14px;overflow:hidden;background:#101e29;}
[data-testid="stDataFrame"] {border:1px solid #29434b;border-radius:10px;overflow:hidden;}
[data-testid="stAlert"] {border-radius:9px;}
@media(max-width:700px) {.block-container {padding-left:1rem;padding-right:1rem;}.hero {padding:20px;}.match-card {padding:12px;}.club-crest {width:28px;height:28px;flex-basis:28px;}.team {font-size:12px;}.score {font-size:20px;padding:3px 7px;}}

@media(max-width:700px) {
 .match-teams {gap:5px;}
 .team {flex-direction:column;text-align:center;justify-content:center;}
 .team.away {flex-direction:column-reverse;text-align:center;justify-content:center;}
 .probability-labels {font-size:10px;flex-wrap:wrap;}
 .match-footer {font-size:10px;}
 .hero-title {letter-spacing:-.7px;}
 [data-testid="stMetric"] {min-height:80px;padding:12px;}
 [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
 [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {min-width:min(100%,240px);}
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE
# ============================================================

if "workflow_result" not in st.session_state:
    st.session_state.workflow_result = None

if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = None

if "refresh_error" not in st.session_state:
    st.session_state.refresh_error = None


# ============================================================
# SHARED WORKFLOW LOCK
# ============================================================

@st.cache_resource
def get_workflow_lock():
    return threading.Lock()


# ============================================================
# CONSTANTS
# ============================================================

GREEN = "#36e69a"
BLUE = "#60a5fa"
GRAY = "#64748b"
RED = "#e67581"

OUTCOMES = {
    "H": "Home Win",
    "D": "Draw",
    "A": "Away Win"
}


# ============================================================
# HELPERS
# ============================================================

def format_percent(value):

    if value is None or pd.isna(value):
        return "N/A"

    return f"{float(value):.2f}%"


def format_number(value, decimals=4):

    if value is None or pd.isna(value):
        return "N/A"

    return f"{float(value):.{decimals}f}"


def safe_html(value):
    return escape(str(value))


def style_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#101e29",
        plot_bgcolor="#101e29",
        font=dict(color="#dce5f1"),
        margin=dict(l=35, r=25, t=52, b=35),
        hoverlabel=dict(bgcolor="#203a45", font_color="#f1f7fa"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02
        )
    )

    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#29404c", zeroline=False)
    return fig



# ==================================================
# PITCHIQ CLOUD READ CONFIGURATION
# ==================================================

def _pitchiq_cloud_read_mode():
    import os

    return (
        os.getenv("PITCHIQ_STORAGE_MODE", "local")
        .strip()
        .lower()
        == "cloud"
    )


def _pitchiq_read_history():
    if _pitchiq_cloud_read_mode():
        import cloud_adapter

        return cloud_adapter.load_cloud_history_v3()

    return data_engine.load_history_v3()


def _pitchiq_read_predictions():
    if _pitchiq_cloud_read_mode():
        import cloud_adapter

        return (
            cloud_adapter
            .load_cloud_prediction_history_v3()
        )

    return data_engine.load_prediction_history_v3()


def _pitchiq_read_snapshot_payload(
    season,
    snapshot_file=None
):
    if (
        snapshot_file is not None
        or not _pitchiq_cloud_read_mode()
    ):
        return _public_store.load_snapshot(
            snapshot_file=snapshot_file
        )

    import cloud_store

    records = cloud_store.read_cloud_records(
        "published_snapshots",
        page_size=100
    )

    selected = [
        row for row in records
        if int(row["season_start"]) == int(season)
    ]

    if not selected:
        return None

    if len(selected) != 1:
        raise ValueError(
            "Duplicate cloud snapshot detected."
        )

    payload = selected[0]["snapshot_data"]

    if not isinstance(payload, dict):
        raise ValueError(
            "Invalid cloud snapshot payload."
        )

    return payload


def load_local_data():

    with get_workflow_lock():

        history = _pitchiq_read_history()

        predictions = (
            _pitchiq_read_predictions()
        )

    performance = (
        workflow.summarize_workflow_performance_v3(
            predictions
        )
    )

    analytics = (
        workflow.summarize_workflow_analytics_v3(
            predictions
        )
    )

    return history, predictions, performance, analytics


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="brand"><span class="brand-icon">⚽</span>'
        '<span>Pitch<span class="brand-accent">IQ</span></span></div>'
        '<div class="brand-sub">FOOTBALL INTELLIGENCE PLATFORM</div>',
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Match Analysis",
            "Model Performance",
            "Prediction History",
            "League Standings",
            "System Status"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Configuration")

    import hmac
    import time

    def _pitchiq_secret(name):
        try:
            value = st.secrets.get(name, "")
        except FileNotFoundError:
            value = ""

        return str(value or os.getenv(name, ""))

    admin_password = _pitchiq_secret("ADMIN_PASSWORD")

    if "_pitchiq_admin_authenticated" not in st.session_state:
        st.session_state["_pitchiq_admin_authenticated"] = False

    if "_pitchiq_login_retry" not in st.session_state:
        st.session_state["_pitchiq_login_retry"] = 0.0

    if not admin_password:
        st.session_state["_pitchiq_admin_authenticated"] = False

    # Bind authentication to the configured password version.
    import hashlib

    _admin_version = hashlib.sha256(
        admin_password.encode("utf-8")
    ).hexdigest()

    is_admin = bool(
        admin_password
        and st.session_state["_pitchiq_admin_authenticated"]
        and st.session_state.get("_pitchiq_admin_version")
            == _admin_version
    )

    if is_admin:

        st.success("Administrator mode")

        if st.button("Sign out", key="pitchiq_admin_logout"):

            for _key in list(st.session_state.keys()):
                del st.session_state[_key]

            st.rerun()

    else:

        st.caption("Public viewing mode")

        with st.expander("Administrator login"):

            if not admin_password:

                st.caption("Administrator login unavailable.")

            else:

                with st.form(
                    "pitchiq_admin_login",
                    clear_on_submit=True
                ):

                    entered_password = st.text_input(
                        "Administrator password",
                        type="password"
                    )

                    login_clicked = st.form_submit_button(
                        "Sign in",
                        use_container_width=True
                    )

                if login_clicked:

                    if time.monotonic() < st.session_state[
                        "_pitchiq_login_retry"
                    ]:

                        st.warning("Please wait before retrying.")

                    elif hmac.compare_digest(
                        entered_password.encode("utf-8"),
                        admin_password.encode("utf-8")
                    ):

                        st.session_state[
                            "_pitchiq_admin_authenticated"
                        ] = True

                        st.session_state[
                            "_pitchiq_admin_version"
                        ] = _admin_version

                        st.rerun()

                    else:

                        st.session_state[
                            "_pitchiq_login_retry"
                        ] = time.monotonic() + 5

                        st.error("Incorrect password.")

    api_key = ""
    refresh_button = False
    cloud_commit_requested = False
    cloud_confirm = False
    save_predictions = False
    season_start = 2026
    number_of_matches = 10

    if is_admin:
        api_key = _pitchiq_secret("FOOTBALL_DATA_API_KEY")

        if not api_key:
            api_key = _pitchiq_secret("FOOTBALL_API_KEY")

        if not api_key:
            st.warning("Server API key is not configured.")


        if _pitchiq_cloud_read_mode():
            st.caption("Season: 2026/27")
        else:
            season_start = st.number_input(
                "Season start",
                min_value=2026,
                max_value=2035,
                value=2026,
                step=1
            )

        number_of_matches = st.slider(
            "Number of predictions",
            min_value=1,
            max_value=20,
            value=10
        )

        if _pitchiq_cloud_read_mode():
            st.caption("Cloud-first refresh. Validation rolls back all changes.")
            refresh_button = st.button(
                "Validate cloud refresh",
                type="primary",
                use_container_width=True
            )
            if os.getenv("PITCHIQ_ENABLE_PRODUCTION_REFRESH") == "true":
                cloud_confirm = st.checkbox(
                    "Confirm publication to the cloud database",
                    value=False,
                    key="pitchiq_confirm_cloud_publication"
                )
                cloud_commit_requested = st.button(
                    "Publish cloud refresh",
                    disabled=not cloud_confirm,
                    use_container_width=True
                )
                st.caption("Publication also requires the database authorization gate.")
            else:
                st.info("Production publication is disabled.")
        else:
            save_predictions = st.checkbox(
                "Save and synchronize predictions",
                value=False
            )

            st.caption(
                "Refreshing can update historical data even "
                "when prediction saving is disabled."
            )

            refresh_button = st.button(
                "Refresh & Predict",
                type="primary",
                use_container_width=True
            )

        st.divider()

        if st.button("Load club crests", use_container_width=True):
            if not api_key.strip():
                st.warning("Enter your API key first.")
            else:
                try:
                    import requests
                    response = requests.get(
                        "https://api.football-data.org/v4/competitions/PL/teams",
                        params={"season": int(season_start)},
                        headers={"X-Auth-Token": api_key.strip()},
                        timeout=15,
                        allow_redirects=False,
                    )
                    if response.status_code != 200:
                        raise ValueError("Crest request unsuccessful")
                    mapping = getattr(data_engine, "team_mapping_v3", {})
                    crests = {}
                    for team in response.json()["teams"]:
                        url = team.get("crest") or ""
                        parsed = urlsplit(url)
                        if parsed.scheme != "https" or parsed.netloc != "crests.football-data.org":
                            continue
                        for name in (team.get("name"), team.get("shortName"), mapping.get(team.get("name"))):
                            if name:
                                crests[str(name).casefold()] = url
                    st.session_state["club_crests"] = crests
                    st.session_state["crest_season"] = int(season_start)
                    st.success(f"Loaded {len(set(crests.values()))} club crests.")
                except Exception:
                    st.warning("Crests unavailable. Existing initials remain visible.")


    st.caption("MODEL VERSION")
    st.markdown("**V3.0 Ensemble**")

    st.caption("LEAGUE")
    st.markdown("**Premier League**")

    if st.session_state.last_refresh:

        st.caption("LAST SUCCESSFUL REFRESH")

        st.write(st.session_state.last_refresh)


# ============================================================
# EXECUTE PRODUCTION WORKFLOW
# ============================================================



# PITCHIQ_PUBLIC_SNAPSHOT_V1

import snapshot_store as _public_store

_PUBLIC_COLUMNS = [
    "MatchID",
    "Home Team",
    "Away Team",
    "Home Win (%)",
    "Draw (%)",
    "Away Win (%)",
    "Standard Prediction",
    "Draw Sensitive Prediction",
    "Selected Confidence (%)",
    "Expected Home Goals",
    "Expected Away Goals",
    "Most Likely Score",
    "Over 2.5 Goals (%)",
    "BTTS (%)",
    "Kickoff IST",
    "PublishedUTC",
    "SnapshotSeason"
]


def _extract_public_dashboard(payload):

    if isinstance(payload, pd.DataFrame):
        return payload.copy()

    if isinstance(payload, list):
        if not payload:
            return pd.DataFrame()

        if all(isinstance(item, dict) for item in payload):
            frame = pd.DataFrame(payload)

            if "MatchID" in frame.columns:
                return frame

    if isinstance(payload, dict):

        for key in (
            "dashboard",
            "predictions",
            "records",
            "matches",
            "data"
        ):
            if key in payload:

                frame = _extract_public_dashboard(
                    payload[key]
                )

                if not frame.empty:
                    return frame

    if isinstance(payload, (tuple, list)):

        for item in payload:

            frame = _extract_public_dashboard(item)

            if not frame.empty:
                return frame

    return pd.DataFrame()


def _prepare_public_snapshot(result, season):

    dashboard = result["dashboard"].copy()

    fixtures = result["refresh"]["fixtures"][
        ["MatchID", "KickoffUTC", "Status"]
    ].copy()

    fixtures["KickoffUTC"] = pd.to_datetime(
        fixtures["KickoffUTC"],
        utc=True,
        errors="coerce"
    )

    assert not fixtures["MatchID"].duplicated().any()

    now = pd.Timestamp.now(tz="UTC")

    fixtures = fixtures.loc[
        fixtures["Status"].isin(["TIMED", "SCHEDULED"])
        & fixtures["KickoffUTC"].gt(now)
    ]

    dashboard = dashboard.loc[
        dashboard["MatchID"].isin(fixtures["MatchID"])
    ].copy()

    # Handle empty or fully expired fixture lists safely.

    if dashboard.empty:
        return pd.DataFrame(columns=_PUBLIC_COLUMNS)

    kickoff_lookup = fixtures.set_index(
        "MatchID"
    )["KickoffUTC"]

    dashboard["Kickoff IST"] = (
        dashboard["MatchID"]
        .map(kickoff_lookup)
        .dt.tz_convert("Asia/Kolkata")
        .map(lambda value: value.isoformat())
    )

    dashboard["PublishedUTC"] = now.isoformat()
    dashboard["SnapshotSeason"] = int(season)

    return dashboard[_PUBLIC_COLUMNS].copy()


def _read_public_snapshot(season, snapshot_file=None):

    payload = _pitchiq_read_snapshot_payload(season, snapshot_file=snapshot_file)

    dashboard = _extract_public_dashboard(payload)

    if dashboard.empty:
        return pd.DataFrame(), None

    if not set(_PUBLIC_COLUMNS).issubset(dashboard.columns):
        raise ValueError("Incomplete public snapshot.")

    dashboard = dashboard[_PUBLIC_COLUMNS].copy()

    dashboard["MatchID"] = pd.to_numeric(
        dashboard["MatchID"],
        errors="raise"
    ).astype("int64")

    if dashboard["MatchID"].duplicated().any():
        raise ValueError("Duplicate public fixture IDs.")

    dashboard["SnapshotSeason"] = pd.to_numeric(
        dashboard["SnapshotSeason"],
        errors="coerce"
    )

    dashboard = dashboard.loc[
        dashboard["SnapshotSeason"].eq(int(season))
    ].copy()

    if dashboard.empty:
        return pd.DataFrame(), None

    dashboard["Kickoff IST"] = pd.to_datetime(
        dashboard["Kickoff IST"],
        utc=True,
        errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")

    published = pd.to_datetime(
        dashboard["PublishedUTC"],
        utc=True,
        errors="coerce"
    )

    now = pd.Timestamp.now(tz="UTC")

    dashboard = dashboard.loc[
        dashboard["Kickoff IST"].gt(now)
        & published.notna()
        & published.le(now)
        & published.lt(dashboard["Kickoff IST"])
    ].copy()

    if dashboard.empty:
        return pd.DataFrame(), None

    timestamp = pd.to_datetime(
        dashboard["PublishedUTC"],
        utc=True
    ).max()

    timestamp = timestamp.tz_convert(
        "Asia/Kolkata"
    ).strftime("%d %b %Y, %H:%M IST")

    return dashboard, timestamp



if is_admin and _pitchiq_cloud_read_mode() and (
    refresh_button or cloud_commit_requested
):
    # Never display or cache an unpublished pipeline dashboard.
    st.session_state.pop("cloud_refresh_diagnostics", None)
    st.session_state.workflow_result = None
    st.session_state.refresh_error = None

    if not api_key.strip():
        st.session_state.refresh_error = "Server football API key is not configured."
    elif cloud_commit_requested and (
        refresh_button or not cloud_confirm
        or os.getenv("PITCHIQ_ENABLE_PRODUCTION_REFRESH") != "true"
    ):
        st.session_state.refresh_error = "Publication authorization is missing."
    else:
        try:
            import cloud_runtime

            with st.spinner("Validating cloud data and generating predictions..."):
                with get_workflow_lock():
                    cloud_result = cloud_runtime.run_cloud_runtime_v3(
                        api_key=api_key.strip(),
                        number_of_matches=int(number_of_matches),
                        season_start=int(season_start),
                        calibrated=None,
                        dry_run=not cloud_commit_requested,
                        confirm_write=cloud_commit_requested
                    )

            atomic_report = cloud_result["report"]
            if not (
                atomic_report.get("success") is True
                and atomic_report.get("dry_run") is (not cloud_commit_requested)
                and atomic_report.get("rolled_back") is (not cloud_commit_requested)
                and atomic_report.get("production_writes_enabled") is cloud_commit_requested
                and cloud_result.get("committed") is cloud_commit_requested
            ):
                raise RuntimeError("Unexpected cloud transaction report.")

            # Retain only diagnostics; dashboard data is re-read from storage.
            fresh_workflow = cloud_result["workflow"]
            cloud_report = dict(fresh_workflow["report"])
            for name in ("New Predictions Saved", "Prediction Writes Enabled"):
                if name in cloud_report:
                    cloud_report["Local " + name] = cloud_report.pop(name)
            cloud_report["Storage Mode"] = "cloud"
            cloud_report["Cloud Operation"] = (
                "Committed" if cloud_commit_requested else "Dry run (rolled back)"
            )
            st.session_state.cloud_refresh_diagnostics = {
                "refresh": {
                    "report": dict(fresh_workflow["refresh"]["report"]),
                    "sync_report": dict(fresh_workflow["refresh"]["sync_report"])
                },
                "report": cloud_report,
                "save_report": dict(fresh_workflow["save_report"]),
                "cloud_atomic_report": dict(atomic_report),
                "cloud_summary": dict(cloud_result["summary"]),
                "committed": cloud_commit_requested,
            }

            if cloud_commit_requested:
                st.success("Cloud transaction committed. Reading the published dashboard.")
            else:
                st.success("Cloud validation passed. Transaction rolled back; nothing published.")
        except Exception as error:
            import traceback
            from pathlib import Path

            frames = traceback.extract_tb(error.__traceback__)

            diagnostic = " -> ".join(
                f"{Path(frame.filename).name}:{frame.lineno} ({frame.name})"
                for frame in frames
            )

            print(
                f"PITCHIQ CLOUD ERROR: {type(error).__name__}",
                flush=True
            )
            print(diagnostic, flush=True)

            if is_admin:
                st.code(
                    f"{type(error).__name__}: {diagnostic}",
                    language="text"
                )

            # Avoid displaying credentials or arbitrary remote error bodies.
            st.session_state.refresh_error = (
                f"Cloud refresh failed or could not be confirmed ({type(error).__name__}). "
                "Check database state before retrying."
            )

if is_admin and refresh_button and not _pitchiq_cloud_read_mode():

    if not api_key.strip():

        st.error("Enter your football-data.org API key.")

    else:

        try:

            with st.spinner(
                "Synchronizing data and generating predictions..."
            ):

                with get_workflow_lock():

                    history = data_engine.load_history_v3()

                    workflow.configure_workflow_v3(
                        api_key=api_key.strip(),
                        history=history
                    )

                    result = workflow.run_football_workflow_v3(
                        number_of_matches=int(number_of_matches),
                        season_start=int(season_start),
                        calibrated=None,
                        save_predictions=save_predictions
                    )


                if is_admin:
                    try:
                        with get_workflow_lock():

                            _publish_frame = _prepare_public_snapshot(
                                result,
                                season_start
                            )

                            if not _publish_frame.empty:

                                _public_store.save_snapshot(
                                    _publish_frame,
                                    _PUBLIC_COLUMNS,
                                    int(season_start)
                                )

                                st.success("Public predictions published.")

                    except Exception:
                        st.warning(
                            "Predictions generated, but public snapshot "
                            "publication failed."
                        )

                st.session_state.workflow_result = result

                st.session_state.last_refresh = (
                    datetime.now(timezone.utc)
                    .astimezone(timezone(timedelta(hours=5, minutes=30), "IST"))
                    .strftime("%d %b %Y, %H:%M %Z")
                )

                st.session_state.refresh_error = None

            st.success("Workflow completed successfully.")

        except Exception as error:

            message = str(error)

            if api_key:
                message = message.replace(
                    api_key.strip(),
                    "[REDACTED]"
                )

            st.session_state.refresh_error = message


# ============================================================
# LOAD DASHBOARD DATA
# ============================================================

try:

    (
        local_history,
        local_predictions,
        local_performance,
        local_analytics
    ) = load_local_data()

except Exception:

    if _pitchiq_cloud_read_mode():
        st.error("Unable to load cloud data. Check server configuration and connectivity.")
    else:
        st.error(
            "Unable to load the local databases. "
            "Check the project files and paths."
        )

    st.stop()


if _pitchiq_cloud_read_mode():
    result = st.session_state.get("cloud_refresh_diagnostics") if is_admin else None
else:
    result = st.session_state.workflow_result if is_admin else None

if not _pitchiq_cloud_read_mode() and result is not None:

    dashboard = result["dashboard"].copy()

else:

    dashboard = pd.DataFrame()


# Performance pages always use genuinely persisted records.

prediction_history = local_predictions
performance = local_performance
analytics = local_analytics


if is_admin and st.session_state.refresh_error:

    st.error(
        "Refresh failed: "
        + st.session_state.refresh_error
    )

    if result is not None:
        st.warning("Showing the previous successful snapshot.")


# ============================================================
# DATA FRESHNESS WARNINGS
# ============================================================

if result is not None:

    sync_report = result["refresh"]["sync_report"]

    pending_csv = sync_report.get(
        "Pending CSV Statistics", 0
    )

    pending_api = sync_report.get(
        "Pending API Verification", 0
    )

    if pending_csv or pending_api:

        st.warning(
            f"Data synchronization pending: "
            f"{pending_csv} matches awaiting CSV statistics "
            f"and {pending_api} awaiting API verification. "
            "Predictions may use incomplete recent form data."
        )


# ============================================================
# MATCH CARD COMPONENT
# ============================================================

def club_crest(team):
    """Render an optional local crest, otherwise use a readable monogram."""
    from pathlib import Path
    import base64
    import re

    team = str(team)
    initials = "".join(word[0] for word in team.split() if word)[:3].upper()
    if len(initials) == 1:
        initials = team[:3].upper()
    slug = re.sub(r"[^a-z0-9]+", "-", team.lower()).strip("-")
    folder = Path(__file__).resolve().parent / "assets" / "crests"
    image = ""
    for suffix, mime in ((".png", "image/png"), (".webp", "image/webp")):
        path = folder / (slug + suffix)
        if path.is_file():
            try:
                encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                image = f'<img src="data:{mime};base64,{encoded}" alt="{safe_html(team)} crest">'
            except OSError:
                pass
            break
    if not image:
        url = (st.session_state.get("club_crests", {}).get(team.casefold())
               if st.session_state.get("crest_season") == int(season_start) else None)
        if url:
            image = f'<img src="{safe_html(url)}" alt="{safe_html(initials)}" referrerpolicy="no-referrer">'
    return f'<span class="club-crest" title="{safe_html(team)}">{safe_html(initials)}{image}</span>' 



def score_matrix(home_goals, away_goals, maximum=5):
    rates = [float(home_goals), float(away_goals)]
    if not all(np.isfinite(x) and x >= 0 for x in rates):
        raise ValueError("Invalid expected goals")
    vectors = [[exp(-r) * r**k / factorial(k) for k in range(maximum+1)] for r in rates]
    return np.outer(*vectors)


def verified_form_history(history, kickoff):
    required = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    frame = history[required].copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce", utc=True)
    cutoff = pd.Timestamp(kickoff)
    if pd.isna(cutoff):
        return frame.iloc[:0]
    cutoff = cutoff.tz_convert("UTC") if cutoff.tzinfo else cutoff.tz_localize("UTC")
    for column in ("FTHG", "FTAG"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    scores = frame[["FTHG", "FTAG"]]
    valid = np.isfinite(scores).all(axis=1) & scores.ge(0).all(axis=1) & scores.mod(1).eq(0).all(axis=1)
    return frame.loc[valid & frame["Date"].lt(cutoff.normalize())].sort_values("Date", ascending=False, kind="stable")


def team_form(history, team, count=5):
    games = history.loc[history.HomeTeam.eq(team) | history.AwayTeam.eq(team)].head(count).copy()
    home = games.HomeTeam.eq(team)
    games["GF"] = np.where(home, games.FTHG, games.FTAG)
    games["GA"] = np.where(home, games.FTAG, games.FTHG)
    games["Opponent"] = np.where(home, games.AwayTeam, games.HomeTeam)
    games["Venue"] = np.where(home, "Home", "Away")
    games["Result"] = np.select([games.GF.gt(games.GA), games.GF.lt(games.GA)], ["W", "L"], default="D")
    return games


def form_profile(games):
    """Comparable percentage rates; no fitted model or arbitrary scaling."""
    if games.empty:
        return None
    return [
        100 * (3 * games.Result.eq("W").sum() + games.Result.eq("D").sum()) / (3 * len(games)),
        100 * games.GF.ge(2).mean(),
        100 * games.GA.le(1).mean(),
        100 * games.GF.gt(0).mean(),
        100 * games.GA.eq(0).mean(),
    ]


def render_comparison(match, history):
    home, away = match["Home Team"], match["Away Team"]
    history = verified_form_history(history, match.get("Kickoff IST"))
    h, a = team_form(history, home), team_form(history, away)
    st.subheader("Team comparison")
    if h.empty or a.empty:
        st.info("Not enough verified form data for both teams.")
        return
    labels = ["Points earned", "2+ goals scored", "0–1 goals conceded", "Scored at least once", "Clean sheets"]
    fig = go.Figure()
    for name, games, color in ((home,h,GREEN),(away,a,BLUE)):
        values = form_profile(games)
        fig.add_trace(go.Scatterpolar(r=values+[values[0]], theta=labels+[labels[0]],
            name=f"{name} ({len(games)} matches)", fill="toself", opacity=.8,
            line=dict(color=color,width=2), hovertemplate="%{theta}: %{r:.1f}%<extra></extra>"))
    style_chart(fig)
    fig.update_layout(height=420, polar=dict(bgcolor="#101e29", radialaxis=dict(range=[0,100],ticksuffix="%",gridcolor="#29404c"), angularaxis=dict(gridcolor="#29404c")))
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Last five available verified matches per team. Points earned is the percentage of maximum possible points; other axes are percentages of matches meeting each condition. Descriptive, not model feature importance.")
    st.subheader("Match intelligence")
    for col, name, games in ((None,home,h),(None,away,a)):
        st.write(f"**{name}:** {games.Result.eq('W').sum()} wins from {len(games)} matches; "
                 f"{games.GF.mean():.2f} goals scored and {games.GA.mean():.2f} conceded per match; "
                 f"{games.GA.eq(0).sum()} clean sheets.")
    probs = {"Home win":float(match["Home Win (%)"]), "Draw":float(match["Draw (%)"]), "Away win":float(match["Away Win (%)"])}
    if all(np.isfinite(v) for v in probs.values()):
        ranked = sorted(probs.items(),key=lambda x:x[1],reverse=True)
        st.info(f"Model outlook: {ranked[0][0]} leads at {ranked[0][1]:.1f}%, "
                f"{ranked[0][1]-ranked[1][1]:.1f} percentage points ahead of the next outcome. "
                "These estimates are not guarantees.")
    st.caption("Statistical summaries, not causal explanations of the ensemble or live injury/news analysis.")


def build_league_table(history, season):
    rows = history.loc[history["Season"].astype(str).eq(season)].copy()
    rows = verified_form_history(rows, pd.Timestamp.now(tz="UTC").normalize()+pd.Timedelta(days=1))
    if rows.duplicated(["HomeTeam","AwayTeam"]).any():
        raise ValueError("Duplicate season fixtures in history")
    teams = sorted(set(rows.HomeTeam) | set(rows.AwayTeam))
    records = []
    for team in teams:
        games = team_form(rows,team,count=len(rows))
        w,d,l = (int(games.Result.eq(r).sum()) for r in ("W","D","L"))
        gf,ga = int(games.GF.sum()),int(games.GA.sum())
        records.append(dict(Team=team,MP=len(games),W=w,D=d,L=l,GF=gf,GA=ga,GD=gf-ga,Pts=3*w+d))
    table = pd.DataFrame(records,columns=["Team","MP","W","D","L","GF","GA","GD","Pts"])
    table = table.sort_values(["Pts","GD","GF","Team"],ascending=[False,False,False,True]).reset_index(drop=True)
    table.insert(0,"Pos",range(1,len(table)+1))
    return table, rows["Date"].max()


def render_team_intelligence(match, history):
    home, away = match["Home Team"], match["Away Team"]
    st.subheader("Score probability matrix")
    try:
        matrix = score_matrix(match["Expected Home Goals"], match["Expected Away Goals"])
        fig = go.Figure(go.Heatmap(z=matrix*100, x=list(range(6)), y=list(range(6)),
            colorscale=[[0,"#14232e"],[0.5,"#16866a"],[1,"#36e69a"]],
            colorbar=dict(title="%"), hovertemplate="Home %{y} – Away %{x}<br>%{z:.2f}%<extra></extra>"))
        for h in range(6):
            for a in range(6):
                fig.add_annotation(x=a,y=h,text=f"{matrix[h,a]*100:.1f}%",showarrow=False,font=dict(color="#f1f7fa",size=12))
        style_chart(fig)
        fig.update_xaxes(title=f"{away} goals",dtick=1)
        fig.update_yaxes(title=f"{home} goals",dtick=1,autorange="reversed")
        fig.update_layout(height=430)
        st.plotly_chart(fig,use_container_width=True)
        st.caption(f"Independent Poisson estimate from expected goals. Displayed 0–5 grid covers {matrix.sum()*100:.2f}% of probability; higher scores are omitted, not redistributed.")
    except (ValueError, TypeError, OverflowError):
        st.info("Score matrix unavailable for these expected goals.")
    st.subheader("Recent team form")
    history = verified_form_history(history, match.get("Kickoff IST"))
    st.caption("Last five available verified league matches, newest first. Excludes the fixture's UTC calendar day and later dates; may include prior seasons.")
    for col, team in zip(st.columns(2), (home, away)):
        with col:
            st.markdown(f"**{team}**")
            games = team_form(history, team)
            if games.empty:
                st.info("No verified matches available.")
                continue
            colors = {"W":"#16794f","D":"#64748b","L":"#a83b49"}
            badges = "".join(f'<span style="display:inline-block;background:{colors[r]};color:white;padding:7px 12px;border-radius:6px;margin-right:5px;font-weight:700">{r}</span>' for r in games.Result)
            st.markdown(badges, unsafe_allow_html=True)
            a,b,c = st.columns(3)
            a.metric("Wins", int(games.Result.eq("W").sum()))
            b.metric("Goals for", int(games.GF.sum()))
            c.metric("Goals against", int(games.GA.sum()))
            view = games[["Date","Opponent","Venue","GF","GA","Result"]].copy()
            view["Date"] = view.Date.dt.strftime("%d %b %Y")
            st.dataframe(view, hide_index=True, use_container_width=True)
    st.subheader("Head-to-head")
    h2h = history.loc[(history.HomeTeam.eq(home)&history.AwayTeam.eq(away)) | (history.HomeTeam.eq(away)&history.AwayTeam.eq(home))]
    games = team_form(h2h, home)
    if games.empty:
        st.info("No verified head-to-head matches available.")
    else:
        a,b,c = st.columns(3)
        a.metric(f"{home} wins", int(games.Result.eq("W").sum()))
        b.metric("Draws", int(games.Result.eq("D").sum()))
        c.metric(f"{away} wins", int(games.Result.eq("L").sum()))
        view = games[["Date","HomeTeam","AwayTeam","FTHG","FTAG"]].copy()
        view["Date"] = view.Date.dt.strftime("%d %b %Y")
        st.dataframe(view,hide_index=True,use_container_width=True)
        st.caption(f"Based on the last {len(games)} available league meetings.")

def render_match_card(row):
    home = safe_html(row["Home Team"])
    away = safe_html(row["Away Team"])
    home_prob = float(row["Home Win (%)"])
    draw_prob = float(row["Draw (%)"])
    away_prob = float(row["Away Win (%)"])
    score = safe_html(row["Most Likely Score"])
    prediction = safe_html(OUTCOMES.get(row["Draw Sensitive Prediction"], row["Draw Sensitive Prediction"]))
    btts = float(row["BTTS (%)"])
    over25 = float(row["Over 2.5 Goals (%)"])
    kickoff = row.get("Kickoff IST")
    date = kickoff.strftime("%d %b · %I:%M %p IST") if pd.notna(kickoff) else "Kickoff unavailable"
    home_crest = club_crest(row["Home Team"])
    away_crest = club_crest(row["Away Team"])
    html = f"""
    <div class="match-card">
      <div class="match-top"><span class="small-label">PREMIER LEAGUE · UPCOMING</span><span class="match-date">{safe_html(date)}</span></div>
      <div class="match-teams">
        <div class="team">{home_crest}<span>{home}</span></div>
        <div class="score-box"><span class="score">{score}</span><span class="score-label">LIKELY SCORE</span></div>
        <div class="team away"><span>{away}</span>{away_crest}</div>
      </div>
      <div class="probability-bar" aria-label="Home, draw and away probabilities">
        <div style="width:{home_prob:.3f}%;background:{GREEN};"></div>
        <div style="width:{draw_prob:.3f}%;background:{GRAY};"></div>
        <div style="width:{away_prob:.3f}%;background:{RED};"></div>
      </div>
      <div class="probability-labels">
        <span><i class="dot" style="background:{GREEN}"></i>Home {home_prob:.1f}%</span>
        <span><i class="dot" style="background:{GRAY}"></i>Draw {draw_prob:.1f}%</span>
        <span><i class="dot" style="background:{RED}"></i>Away {away_prob:.1f}%</span>
      </div>
      <div class="match-footer">
        <span>Draw-sensitive: <strong>{prediction}</strong></span>
        <span>Over 2.5: <strong>{over25:.1f}%</strong></span>
        <span>BTTS: <strong>{btts:.1f}%</strong></span>
      </div>
    </div>
    """
    st.markdown("".join(line.strip() for line in html.splitlines()), unsafe_allow_html=True)


# ============================================================
# FILTER CURRENTLY UPCOMING SNAPSHOT FIXTURES
# ============================================================

if not _pitchiq_cloud_read_mode() and result is not None and not dashboard.empty:

    fixture_times = result["refresh"]["fixtures"][
        ["MatchID", "KickoffUTC", "Status"]
    ].copy()

    fixture_times["KickoffUTC"] = pd.to_datetime(
        fixture_times["KickoffUTC"],
        utc=True,
        errors="coerce"
    )

    eligible_fixtures = fixture_times.loc[
        fixture_times["Status"].isin(["TIMED", "SCHEDULED"])
        & (
            fixture_times["KickoffUTC"]
            > pd.Timestamp.now(tz="UTC")
        )
    ]

    dashboard = dashboard.loc[
        dashboard["MatchID"].isin(
            eligible_fixtures["MatchID"]
        )
    ].copy()

    kickoff_lookup = eligible_fixtures.set_index(
        "MatchID"
    )["KickoffUTC"]

    dashboard["Kickoff IST"] = (
        dashboard["MatchID"]
        .map(kickoff_lookup)
        .dt.tz_convert("Asia/Kolkata")
    )


# Restore published forecasts for public visitors.
# Keep actual workflow reports separate.

if _pitchiq_cloud_read_mode() or not is_admin or dashboard.empty:

    try:

        with get_workflow_lock():

            _published_dashboard, _published_time = (
                _read_public_snapshot(season_start)
            )

        if _pitchiq_cloud_read_mode() or not is_admin or not _published_dashboard.empty:

            dashboard = _published_dashboard.copy()

            st.session_state.last_refresh = (
                _published_time
            )

    except Exception:

        if _pitchiq_cloud_read_mode() or not is_admin:
            dashboard = pd.DataFrame()
            st.session_state.last_refresh = None

        st.warning(
            "Published predictions are temporarily unavailable."
        )



# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <div class="small-label">
            MACHINE LEARNING · FOOTBALL ANALYTICS
        </div>
        <div class="hero-title">
            Intelligence <span>behind the game.</span>
        </div>
        <div class="hero-subtitle">
            Advanced match forecasting powered by
            96 engineered features and V3 ensemble inference.
        </div>
        <div class="hero-meta"><span class="hero-chip">V3 ENSEMBLE</span><span class="hero-chip">PREMIER LEAGUE</span><span class="hero-chip">POISSON GOAL MODEL</span></div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Historical Matches",
        f"{len(local_history):,}"
    )

    c2.metric("Engineered Features", 96)

    c3.metric(
        "Upcoming Predictions",
        len(dashboard)
    )

    c4.metric(
        "Tracked Accuracy",
        format_percent(
            performance["Standard Accuracy (%)"]
        )
    )

    st.markdown("### Upcoming match predictions")
    if st.session_state.last_refresh:
        st.caption(f"Last successful refresh: {st.session_state.last_refresh}")

    if dashboard.empty:

        st.info(
            "No published predictions available. "
            "Awaiting the next administrator refresh."
        )

    else:

        st.caption(
            "Predictions from the last successful refresh. "
            "Probabilities are estimates, not guarantees."
        )

        sort_option = st.selectbox(
            "Sort matches",
            [
                "Kickoff time",
                "Highest confidence"
            ]
        )

        if sort_option == "Highest confidence":

            matches = dashboard.sort_values(
                "Selected Confidence (%)",
                ascending=False
            )

        else:

            matches = dashboard.sort_values(
                "Kickoff IST"
            )

        cols = st.columns(2)

        for index, (_, row) in enumerate(matches.iterrows()):

            with cols[index % 2]:

                render_match_card(row)



# ============================================================
# PAGE 2 — INDIVIDUAL MATCH ANALYSIS
# ============================================================

elif page == "Match Analysis":

    st.title("Match Analysis")

    st.caption(
        "Explore outcome probabilities and goal forecasts."
    )

    if dashboard.empty:

        st.info("No upcoming published predictions are available.")

    else:

        match_options = {
            int(row["MatchID"]):
                f'{row["Home Team"]} vs {row["Away Team"]}'
            for _, row in dashboard.iterrows()
        }

        selected_id = st.selectbox(
            "Select a fixture",
            options=list(match_options),
            format_func=lambda x: match_options[x]
        )

        match = dashboard.loc[
            dashboard["MatchID"].eq(selected_id)
        ].iloc[0]

        st.subheader(
            f'{match["Home Team"]} vs {match["Away Team"]}'
        )

        render_match_card(match)

        a, b, c, d = st.columns(4)

        a.metric(
            "Expected Home Goals",
            format_number(
                match["Expected Home Goals"], 2
            )
        )

        b.metric(
            "Expected Away Goals",
            format_number(
                match["Expected Away Goals"], 2
            )
        )

        c.metric(
            "Most Likely Score",
            match["Most Likely Score"]
        )

        d.metric(
            "Selected Confidence",
            format_percent(
                match["Selected Confidence (%)"]
            )
        )

        left, right = st.columns(2)

        with left:

            st.subheader("Outcome probabilities")

            fig = go.Figure(
                go.Bar(
                    x=["Home Win", "Draw", "Away Win"],
                    y=[
                        match["Home Win (%)"],
                        match["Draw (%)"],
                        match["Away Win (%)"]
                    ],
                    marker_color=[GREEN, GRAY, RED],
                    text=[
                        format_percent(match["Home Win (%)"]),
                        format_percent(match["Draw (%)"]),
                        format_percent(match["Away Win (%)"])
                    ],
                    textposition="outside"
                )
            )

            fig.update_yaxes(
                range=[0, 110],
                title="Probability (%)"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        with right:

            st.subheader("Goal probabilities")

            fig = go.Figure(
                go.Bar(
                    x=["Over 2.5 Goals", "BTTS"],
                    y=[
                        match["Over 2.5 Goals (%)"],
                        match["BTTS (%)"]
                    ],
                    marker_color=[BLUE, GREEN],
                    text=[
                        format_percent(
                            match["Over 2.5 Goals (%)"]
                        ),
                        format_percent(match["BTTS (%)"])
                    ],
                    textposition="outside"
                )
            )

            fig.update_yaxes(range=[0, 110])

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        st.subheader("Goal forecast breakdown")
        goals_a, goals_b = st.columns(2)
        with goals_a:
            st.caption("Total goals probability")
            st.progress(float(match["Over 2.5 Goals (%)"]) / 100)
            st.write(f'Over 2.5: {match["Over 2.5 Goals (%)"]:.1f}%  ·  Under 2.5: {100 - match["Over 2.5 Goals (%)"]:.1f}%')
        with goals_b:
            st.caption("Both teams to score")
            st.progress(float(match["BTTS (%)"]) / 100)
            st.write(f'Yes: {match["BTTS (%)"]:.1f}%  ·  No: {100 - match["BTTS (%)"]:.1f}%')

        render_team_intelligence(match, _pitchiq_read_history())
        render_comparison(match, _pitchiq_read_history())

        st.subheader("Prediction strategies")

        a, b = st.columns(2)

        a.metric(
            "Standard Prediction",
            OUTCOMES.get(
                match["Standard Prediction"],
                match["Standard Prediction"]
            )
        )

        b.metric(
            "Draw-Sensitive Prediction",
            OUTCOMES.get(
                match["Draw Sensitive Prediction"],
                match["Draw Sensitive Prediction"]
            )
        )

        st.caption(
            "The most likely score comes from the "
            "Poisson goal model. It can differ from "
            "the ensemble's most probable outcome."
        )


# ============================================================
# PAGE 3 — MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("Model Performance")

    st.caption(
        "Evaluation using persisted prediction records only."
    )

    a, b, c = st.columns(3)

    a.metric(
        "Total Predictions",
        performance["Total Predictions"]
    )

    b.metric(
        "Completed",
        performance["Completed Predictions"]
    )

    c.metric(
        "Unresolved",
        performance["Unresolved Predictions"]
    )

    if not performance["Evaluation Available"]:

        st.info("No completed predictions available yet.")

    else:

        if performance["Completed Predictions"] < 100:

            st.warning(
                "Limited evaluation sample. Current accuracy "
                "may not represent long-term model performance."
            )

        a, b, c, d = st.columns(4)

        a.metric(
            "Standard Accuracy",
            format_percent(
                performance["Standard Accuracy (%)"]
            )
        )

        b.metric(
            "Draw-Sensitive Accuracy",
            format_percent(
                performance["Draw Sensitive Accuracy (%)"]
            )
        )

        c.metric(
            "Log Loss",
            format_number(
                performance["Multiclass Log Loss"]
            )
        )

        d.metric(
            "Brier Score",
            format_number(
                performance["Multiclass Brier Score"]
            )
        )

        st.subheader("Cumulative prediction accuracy")

        accuracy = analytics["accuracy_history"].copy()

        accuracy["Prediction Number"] = np.arange(
            1, len(accuracy) + 1
        )

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=accuracy["Prediction Number"],
                y=accuracy[
                    "Standard Cumulative Accuracy (%)"
                ],
                name="Standard",
                mode="lines+markers",
                line=dict(color=BLUE, width=3)
            )
        )

        fig.add_trace(
            go.Scatter(
                x=accuracy["Prediction Number"],
                y=accuracy[
                    "Draw Sensitive Cumulative Accuracy (%)"
                ],
                name="Draw Sensitive",
                mode="lines+markers",
                line=dict(color=GREEN, width=3)
            )
        )

        fig.update_yaxes(
            range=[0, 105],
            title="Accuracy (%)"
        )

        fig.update_xaxes(title="Completed predictions")

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        left, right = st.columns(2)

        with left:

            st.subheader("Outcome distribution")

            distribution = (
                analytics["outcome_distribution"].copy()
            )

            distribution["Outcome"] = (
                distribution["Outcome"].map(OUTCOMES)
            )

            fig = px.bar(
                distribution,
                x="Outcome",
                y=["Actual", "Standard", "Draw Sensitive"],
                barmode="group",
                color_discrete_sequence=[
                    GRAY, BLUE, GREEN
                ]
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        with right:

            st.subheader("Prediction status")

            fig = go.Figure(
                go.Pie(
                    labels=["Completed", "Unresolved"],
                    values=[
                        performance["Completed Predictions"],
                        performance["Unresolved Predictions"]
                    ],
                    hole=0.65,
                    marker_colors=[GREEN, GRAY]
                )
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        with st.expander("Understanding model metrics"):

            st.write(
                "Accuracy measures the proportion of correct "
                "outcome predictions. Log loss evaluates the "
                "probabilities assigned to actual outcomes. "
                "The multiclass Brier score measures squared "
                "probability errors. Lower log loss and Brier "
                "score are better."
            )


# ============================================================
# PAGE 4 — PREDICTION HISTORY
# ============================================================

elif page == "Prediction History":

    st.title("Prediction History")

    st.caption(
        "Review previously stored predictions and actual results."
    )

    records = prediction_history.copy()

    if records.empty:

        st.info("No stored predictions are available.")

    else:

        a, b, c = st.columns(3)

        with a:

            status_filter = st.selectbox(
                "Match status",
                ["All"] + sorted(
                    records["MatchStatus"]
                    .dropna()
                    .unique()
                    .tolist()
                )
            )

        with b:

            all_teams = sorted(
                set(records["HomeTeam"].dropna())
                | set(records["AwayTeam"].dropna())
            )

            selected_team = st.selectbox(
                "Team",
                ["All Teams"] + all_teams
            )

        with c:

            correctness = st.selectbox(
                "Standard prediction result",
                ["All", "Correct", "Incorrect", "Unresolved"]
            )

        if status_filter != "All":

            records = records.loc[
                records["MatchStatus"].eq(status_filter)
            ]

        if selected_team != "All Teams":

            records = records.loc[
                records["HomeTeam"].eq(selected_team)
                | records["AwayTeam"].eq(selected_team)
            ]

        standard_correct = pd.to_numeric(
            records["StandardCorrect"],
            errors="coerce"
        )

        if correctness == "Correct":
            records = records.loc[standard_correct.eq(1)]

        elif correctness == "Incorrect":
            records = records.loc[standard_correct.eq(0)]

        elif correctness == "Unresolved":
            records = records.loc[standard_correct.isna()]

        records = records.sort_values(
            "KickoffUTC",
            ascending=False
        )

        st.metric("Matching Records", len(records))

        display_columns = [
            "KickoffUTC",
            "HomeTeam",
            "AwayTeam",
            "StandardPrediction",
            "DrawSensitivePrediction",
            "MostLikelyScore",
            "ActualHomeGoals",
            "ActualAwayGoals",
            "ActualResult",
            "StandardCorrect",
            "DrawSensitiveCorrect",
            "MatchStatus"
        ]

        table = records[display_columns].copy()
        table["KickoffUTC"] = pd.to_datetime(table["KickoffUTC"], utc=True, errors="coerce").dt.tz_convert("Asia/Kolkata").dt.strftime("%d %b %Y · %I:%M %p")
        for column in ["StandardPrediction", "DrawSensitivePrediction", "ActualResult"]:
            table[column] = table[column].map(OUTCOMES).fillna("—")
        for column in ["StandardCorrect", "DrawSensitiveCorrect"]:
            table[column] = pd.to_numeric(table[column], errors="coerce").map({1: "Correct", 0: "Incorrect"}).fillna("Pending")
        table = table.rename(columns={"KickoffUTC": "Kickoff (IST)", "HomeTeam": "Home", "AwayTeam": "Away", "StandardPrediction": "Standard", "DrawSensitivePrediction": "Draw-sensitive", "MostLikelyScore": "Likely score", "ActualHomeGoals": "Home goals", "ActualAwayGoals": "Away goals", "ActualResult": "Actual outcome", "StandardCorrect": "Standard result", "DrawSensitiveCorrect": "Draw-sensitive result", "MatchStatus": "Status"})
        st.dataframe(
            table,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "Download Prediction History",
            data=records.to_csv(index=False),
            file_name="pitchiq_prediction_history.csv",
            mime="text/csv"
        )


# ============================================================
# PAGE 5 — SYSTEM STATUS
# ============================================================

elif page == "League Standings":
    st.title("League Standings")
    season = f"{int(season_start)}/{str(int(season_start)+1)[-2:]}"
    st.caption(f"Premier League · {season} · calculated from locally stored verified results")
    try:
        table, latest = build_league_table(local_history, season)
        if table.empty:
            st.info("No verified results for this season. Refresh the data first.")
        else:
            a,b,c = st.columns(3)
            a.metric("Teams with results",len(table))
            b.metric("Verified matches",int(table.MP.sum()//2))
            c.metric("Latest result",latest.strftime("%d %b %Y"))
            st.dataframe(table,hide_index=True,use_container_width=True)
            st.caption("Unofficial results-based table. Does not include point deductions or special tie-breaks; tied teams on points, goal difference and goals scored are listed alphabetically. Pending matches are excluded.")
            st.download_button("Download standings",table.to_csv(index=False),file_name="pitchiq_standings.csv",mime="text/csv")
    except (ValueError, KeyError, TypeError):
        st.warning("Standings unavailable: check the historical data schema and integrity.")

elif page == "System Status":

    st.title("System Status")
    cloud_mode = _pitchiq_cloud_read_mode()
    st.caption(
        "Cloud infrastructure · Published data and refresh health"
        if cloud_mode else "Local infrastructure · Stored data and refresh health"
    )

    a, b, c, d = st.columns(4)
    a.metric("Historical matches", f"{len(local_history):,}")
    b.metric("Prediction records", f"{len(local_predictions):,}")
    c.metric("Upcoming predictions", len(dashboard))
    d.metric("Model version", "3.0")

    st.subheader("Data & publication")

    latest_date = pd.to_datetime(
        local_history["Date"], errors="coerce"
    ).max() if "Date" in local_history.columns else pd.NaT

    latest_label = (
        latest_date.strftime("%d %b %Y")
        if pd.notna(latest_date) else "Unavailable"
    )

    if cloud_mode:
        import cloud_store

        # Read only the publication record for the selected season.
        # Never render raw metadata, credentials or authorization records.
        publication_time = None
        publication_count = None
        publication_read_ok = False
        snapshot_time = None
        snapshot_count = None
        snapshot_read_ok = False

        def _status_timestamp(value):
            parsed = pd.to_datetime(value, utc=True, errors="coerce")
            if pd.isna(parsed) or parsed > pd.Timestamp.now(tz="UTC"):
                return None
            return parsed

        def _status_time_label(value):
            if value is None:
                return "Unavailable"
            return value.tz_convert("Asia/Kolkata").strftime(
                "%d %b %Y · %I:%M %p IST"
            )

        try:
            response = cloud_store.cloud_request(
                "GET", "refresh_metadata",
                params={
                    "select": "metadata_key,metadata_value,updated_at",
                    "metadata_key": f"eq.last_successful_refresh_v3:{int(season_start)}",
                    "limit": 2,
                },
            )
            rows = response.json()
            if not isinstance(rows, list) or len(rows) > 1:
                raise ValueError("Invalid publication metadata")
            if rows:
                publication_time = _status_timestamp(rows[0].get("updated_at"))
                metadata = rows[0].get("metadata_value")
                if not isinstance(metadata, dict) or publication_time is None:
                    raise ValueError("Invalid publication metadata")
                count = metadata.get("prediction_count")
                if type(count) is int and count >= 0:
                    publication_count = count
            publication_read_ok = True
        except Exception:
            publication_time = None
            publication_count = None

        try:
            # Read the persisted snapshot, not the upcoming-only dashboard.
            # Publication remains visible even after all fixtures kick off.
            snapshot = _pitchiq_read_snapshot_payload(season_start)
            if snapshot is not None:
                snapshot_time = _status_timestamp(snapshot.get("published_at_utc"))
                count = snapshot.get("prediction_count")
                if snapshot_time is None or type(count) is not int or count < 1:
                    raise ValueError("Invalid snapshot status")
                snapshot_count = count
            snapshot_read_ok = True
        except Exception:
            snapshot_time = None
            snapshot_count = None

        left, right = st.columns(2)

        with left:
            st.caption("LATEST STORED MATCH")
            st.markdown(f"**{latest_label}**")
            st.caption("LAST SUCCESSFUL CLOUD PUBLICATION")
            st.markdown(f"**{_status_time_label(publication_time)}**")
            st.caption("PUBLISHED SNAPSHOT")
            st.markdown(f"**{_status_time_label(snapshot_time)}**")

        with right:
            st.caption("PUBLISHED PREDICTIONS")
            st.markdown(f"**{snapshot_count if snapshot_count is not None else 'Unavailable'}**")
            st.caption("STORAGE")
            st.markdown("**Supabase · PostgreSQL**")
            st.caption("REFRESH SCHEDULE")
            st.markdown("**Every 6 hours · GitHub Actions**")

        st.subheader("Cloud health")
        st.success("Historical and prediction data loaded from Supabase.")

        if not publication_read_ok or not snapshot_read_ok:
            st.warning("Publication status could not be fully checked. Stored data may still be available.")
        elif publication_time is None or snapshot_time is None:
            st.info("No confirmed cloud publication for the selected season.")
        elif publication_count is not None and publication_count != snapshot_count:
            st.warning("Publication and snapshot counts differ. Refresh status is not confirmed.")
        else:
            age = pd.Timestamp.now(tz="UTC") - publication_time
            hours = age.total_seconds() / 3600
            if hours <= 12:
                st.success(f"Published snapshot available · last successful publication {hours:.1f} hours ago.")
            else:
                st.warning(f"Published snapshot available · last successful publication {hours:.1f} hours ago. Refresh may be delayed.")
            if dashboard.empty:
                st.info("No currently upcoming fixtures in the published snapshot.")

        st.caption(
            "Publication time comes from persistent database metadata. "
            "The schedule is the configured cadence, not a live check of GitHub Actions, "
            "the football API or the latest attempted refresh. "
            "Freshness warning threshold: 12 hours."
        )

    else:
        st.write("Latest stored match:", latest_label)
        st.caption("Storage: local files")
        if st.session_state.last_refresh:
            st.write("Last published snapshot:", st.session_state.last_refresh)

    if result is None:

        if not cloud_mode and is_admin:
            st.info("No local refresh performed in this session.")

    else:

        sync = result["refresh"]["sync_report"]

        a, b, c = st.columns(3)

        a.metric(
            "Verified Matches",
            sync.get("Verified Matches", 0)
        )

        b.metric(
            "Pending CSV",
            sync.get("Pending CSV Statistics", 0)
        )

        c.metric(
            "Pending API",
            sync.get("Pending API Verification", 0)
        )

        if sync.get("Data Sources Fully Synchronized", False):

            st.success(
                "Both data sources were synchronized "
                "at the last successful refresh."
            )

        else:

            st.warning(
                "Some records are awaiting verification."
            )

        if _pitchiq_cloud_read_mode() and is_admin:
            st.subheader("Cloud transaction")
            if result["committed"]:
                st.success("Cloud transaction committed.")
            else:
                st.info("Dry run rolled back. The dashboard shows only the published cloud snapshot.")
            st.json(result["cloud_summary"])
            with st.expander("Atomic execution report"):
                st.json(result["cloud_atomic_report"])

        st.subheader("Workflow report")

        report = pd.DataFrame(
            [
                {"Metric": str(key), "Value": str(value)}
                for key, value in result["report"].items()
            ]
        )

        st.dataframe(
            report,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("Data refresh report")

        refresh_report = result["refresh"]["report"]
        x, y, z = st.columns(3)
        x.metric("New historical matches", refresh_report.get("New Matches Added", "N/A"))
        y.metric("Historical corrections", refresh_report.get("Historical Corrections", "N/A"))
        z.metric("Refresh time (s)", refresh_report.get("Execution Time (s)", "N/A"))
        with st.expander("Raw data refresh report"):
            st.json(refresh_report)

        with st.expander("Synchronization details"):

            st.write(sync)

        with st.expander(
            "Local prediction storage report" if _pitchiq_cloud_read_mode()
            else "Prediction storage report"
        ):
            st.write(result["save_report"])


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    PitchIQ · Football Intelligence Platform<br>
    V3 Ensemble Model · 96 Features · Statistical Forecasting<br>
    Built with Python, Machine Learning and Streamlit
</div>
""", unsafe_allow_html=True)
