"""
pages/Admin.py
Password-protected admin dashboard for the NECN FAQ Assistant.
Opens at  <app-url>/Admin  (it is not linked from the student chat page).

Reads the logs written by app.py:
  analytics_log.csv : timestamp, question, predicted_intent, confidence_pct
  feedback_log.csv  : timestamp, response, feedback (up/down)

Set the password in Streamlit Cloud -> App settings -> Secrets:
  ADMIN_PASSWORD = "choose-a-strong-password"
"""

import hmac
import io
import json
import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="NECN Admin Dashboard", page_icon="📊", layout="wide",
                   initial_sidebar_state="collapsed")

ANALYTICS_LOG = "analytics_log.csv"
FEEDBACK_LOG = "feedback_log.csv"
INTENTS_FILE = "intents.json"
MAX_ATTEMPTS = 5

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, button, input, textarea { font-family: 'Plus Jakarta Sans', sans-serif !important; }
.stApp { background: #fbf8ff; color: #1b1b24; }
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stSidebar"], [data-testid="stSidebarNav"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }
.block-container { max-width: 1150px; padding-top: 1.4rem; }
.admin-title { font-weight: 800; font-size: 1.6rem; color: #1b1b24; margin: 0; }
.admin-sub { color: #00756b; font-weight: 500; margin-bottom: 0.8rem; }
[data-testid="stMetric"] { background: #fff; border: 1px solid #e3e0f1; border-radius: 16px; padding: 14px 16px; }
[data-testid="stMetricValue"] { color: #002a92; font-weight: 800; }
h3 { color: #1b1b24; font-weight: 700 !important; }
div[data-testid="stButton"] button, div[data-testid="stDownloadButton"] button {
    background: #fff !important; color: #002a92 !important; border: 1px solid #d9d6ea !important;
    border-radius: 999px !important; font-weight: 600 !important;
}
</style>
""", unsafe_allow_html=True)


# ---------------- AUTH ----------------

def get_expected_password():
    try:
        value = st.secrets.get("ADMIN_PASSWORD")
    except Exception:
        value = None
    return value or os.environ.get("ADMIN_PASSWORD")


def require_login():
    expected = get_expected_password()
    if not expected:
        st.markdown('<div class="admin-title">📊 NECN Admin Dashboard</div>', unsafe_allow_html=True)
        st.error("Admin access is not set up yet, so this page is locked.")
        st.markdown("Add a password in **Streamlit Cloud → your app → Settings → Secrets**:")
        st.code('ADMIN_PASSWORD = "choose-a-strong-password"', language="toml")
        st.caption("Running locally? Put the same line in `.streamlit/secrets.toml` (never commit that file).")
        st.stop()

    st.session_state.setdefault("admin_ok", False)
    st.session_state.setdefault("admin_fails", 0)
    if st.session_state.admin_ok:
        return

    if st.session_state.admin_fails >= MAX_ATTEMPTS:
        st.error("Too many wrong attempts. Close this tab and try again later.")
        st.stop()

    st.markdown('<div class="admin-title">📊 NECN Admin Dashboard</div>'
                '<div class="admin-sub">Sign in to view chatbot analytics</div>', unsafe_allow_html=True)
    with st.form("login"):
        pw = st.text_input("Admin password", type="password")
        go = st.form_submit_button("Sign in")
    if go:
        if hmac.compare_digest(pw.encode(), str(expected).encode()):
            st.session_state.admin_ok = True
            st.session_state.admin_fails = 0
            st.rerun()
        else:
            st.session_state.admin_fails += 1
            st.error("Wrong password.")
    st.stop()


require_login()


# ---------------- DATA ----------------

@st.cache_data(ttl=5, show_spinner=False)
def load_csv(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, on_bad_lines="skip")
    except Exception:
        return pd.DataFrame()
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"])
    return df


@st.cache_data(show_spinner=False)
def load_intent_tags():
    try:
        with open(INTENTS_FILE, encoding="utf-8") as f:
            return [i["tag"] for i in json.load(f)["intents"]]
    except Exception:
        return []


def in_range(df: pd.DataFrame, days):
    if df.empty or days is None:
        return df
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=days)
    return df[df["timestamp"] >= cutoff]


# ---------------- HEADER ----------------

top_l, top_m, top_r = st.columns([5, 2, 1])
with top_l:
    st.markdown('<div class="admin-title">📊 NECN Admin Dashboard</div>'
                '<div class="admin-sub">How students use the chatbot, and where it needs help</div>',
                unsafe_allow_html=True)
with top_m:
    period = st.selectbox("Period", ["Last 7 days", "Last 30 days", "All time"], index=0, label_visibility="collapsed")
with top_r:
    if st.button("↻ Refresh"):
        st.cache_data.clear()
        st.rerun()

days = {"Last 7 days": 7, "Last 30 days": 30, "All time": None}[period]
analytics = in_range(load_csv(ANALYTICS_LOG), days)
feedback = in_range(load_csv(FEEDBACK_LOG), days)

nav_l, nav_r, _ = st.columns([1.3, 1, 6])
with nav_l:
    try:
        st.page_link("app.py", label="← Back to chatbot")
    except Exception:
        pass
with nav_r:
    if st.button("Sign out"):
        st.session_state.admin_ok = False
        st.rerun()

if analytics.empty:
    st.info("No questions logged yet for this period. Ask the chatbot a few questions, then press Refresh.")
    st.caption("Note: on Streamlit Community Cloud the log files are temporary and reset when the app restarts "
               "or is redeployed.")
    st.stop()

analytics["confidence_pct"] = pd.to_numeric(analytics.get("confidence_pct"), errors="coerce")
analytics["is_oos"] = analytics["predicted_intent"].eq("unrecognized")

# ---------------- KPIs ----------------

total = len(analytics)
oos_n = int(analytics["is_oos"].sum())
avg_conf = analytics.loc[~analytics["is_oos"], "confidence_pct"].mean()
up_n = int((feedback.get("feedback") == "up").sum()) if not feedback.empty else 0
down_n = int((feedback.get("feedback") == "down").sum()) if not feedback.empty else 0
rated = up_n + down_n

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Questions asked", f"{total:,}")
k2.metric("Avg confidence", f"{avg_conf:.0f}%" if pd.notna(avg_conf) else "–", help="Answered questions only")
k3.metric("Out of scope", f"{oos_n / total * 100:.0f}%", help=f"{oos_n} questions the bot couldn't answer")
k4.metric("Satisfaction", f"{up_n / rated * 100:.0f}%" if rated else "–", help="Share of 👍 among rated answers")
k5.metric("Ratings", f"{rated}", help=f"👍 {up_n}  ·  👎 {down_n}")

# ---------------- CHARTS ----------------

c1, c2 = st.columns(2)
with c1:
    st.markdown("### Questions per day")
    per_day = analytics.set_index("timestamp").resample("D").size().rename("questions")
    st.bar_chart(per_day, color="#002a92", height=280)
with c2:
    st.markdown("### Most asked topics")
    topics = analytics.loc[~analytics["is_oos"], "predicted_intent"].value_counts().head(10)
    if topics.empty:
        st.caption("No answered questions yet.")
    else:
        topics_df = topics.rename_axis("topic").reset_index(name="questions")
        try:
            st.bar_chart(topics_df, x="topic", y="questions", color="#00756b",
                         horizontal=True, sort="-questions", height=280)
        except TypeError:  # older Streamlit without the sort option
            st.bar_chart(topics_df.set_index("topic"), color="#00756b", horizontal=True, height=280)

# ---------------- IMPROVE THE BOT ----------------

st.markdown("### 🔧 Questions the bot couldn't answer")
st.caption("These are your best new training examples. Pick some, choose the right topic, and paste the "
           "generated lines into `intents.json`, then run `python train.py`.")

unanswered = (analytics[analytics["is_oos"]]
              .assign(question=lambda d: d["question"].astype(str).str.strip().str.lower())
              .groupby("question").size().sort_values(ascending=False).rename("times asked").reset_index())

if unanswered.empty:
    st.success("Nothing unanswered in this period. 🎉")
else:
    st.dataframe(unanswered, hide_index=True, height=min(320, 38 + 35 * len(unanswered)))
    tags = load_intent_tags()
    if tags:
        pick_q = st.multiselect("Questions to add as training examples", unanswered["question"].tolist())
        pick_tag = st.selectbox("Add them to this topic", tags)
        if pick_q:
            st.code(f'// add inside the "patterns" list of "{pick_tag}" in intents.json\n'
                    + ",\n".join(json.dumps(q) for q in pick_q), language="json")

# ---------------- FEEDBACK ----------------

left, right = st.columns(2)
with left:
    st.markdown("### 👎 Answers students disliked")
    if feedback.empty or down_n == 0:
        st.caption("No thumbs-down ratings in this period.")
    else:
        bad = (feedback[feedback["feedback"] == "down"]
               .groupby("response").size().sort_values(ascending=False).rename("👎").reset_index())
        st.dataframe(bad, hide_index=True, height=300)
with right:
    st.markdown("### Confidence spread")
    answered = analytics.loc[~analytics["is_oos"], "confidence_pct"].dropna()
    if answered.empty:
        st.caption("No answered questions yet.")
    else:
        bins = pd.cut(answered, bins=[0, 50, 60, 70, 80, 90, 100], include_lowest=True)
        spread = bins.value_counts().sort_index()
        spread.index = [f"{int(i.left)}–{int(i.right)}%" for i in spread.index]
        st.bar_chart(spread.rename("answers"), color="#56d8c4", height=300)

# ---------------- RECENT + DOWNLOADS ----------------

st.markdown("### Recent questions")
recent = (analytics.sort_values("timestamp", ascending=False).head(50)
          [["timestamp", "question", "predicted_intent", "confidence_pct"]]
          .rename(columns={"predicted_intent": "topic", "confidence_pct": "confidence %"}))
st.dataframe(recent, hide_index=True, height=360)

d1, d2, _ = st.columns([1, 1, 4])
with d1:
    st.download_button("⬇ Questions CSV", analytics.drop(columns=["is_oos"]).to_csv(index=False),
                       file_name="questions_log.csv", mime="text/csv")
with d2:
    if not feedback.empty:
        st.download_button("⬇ Feedback CSV", feedback.to_csv(index=False),
                           file_name="feedback_log.csv", mime="text/csv")

st.caption("Note: on Streamlit Community Cloud the log files are temporary and reset when the app restarts or is "
           "redeployed. Download the CSVs regularly if you want to keep the history.")
