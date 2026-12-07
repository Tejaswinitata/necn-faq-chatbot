"""
app.py
Streamlit chat interface for the NECN FAQ's Chatbot.
Loads the trained TF-IDF + Linear SVM model and predicts the best-matching
intent for each user message, then returns a relevant response.

Features:
- Purple/blue/pink themed UI with custom fonts
- Left/right aligned chat bubbles with avatars
- Animated typing indicator (delay scales with response length)
- Quick-question suggestion chips
- Confidence score shown under each bot reply
- Thumbs up/down feedback logging (feedback_log.csv)
- Message timestamps
- New Chat reset button
- Basic usage analytics logging (analytics_log.csv)
- Mobile-responsive styling
"""

import csv
import os
import time
import random
import datetime
import numpy as np
import joblib
import streamlit as st

st.set_page_config(page_title="NECN FAQ's Chatbot", page_icon="🎓", layout="centered")

FEEDBACK_LOG = "feedback_log.csv"
ANALYTICS_LOG = "analytics_log.csv"

QUICK_QUESTIONS = [
    "Admissions process",
    "Fee structure",
    "Hostel facilities",
    "Placement details",
    "Library timings",
]


@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    responses = joblib.load("responses.pkl")
    return model, vectorizer, responses


model, vectorizer, responses = load_artifacts()

CONFIDENCE_THRESHOLD = -0.3


def log_row(path, row, header):
    file_exists = os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)


def get_response(user_message: str):
    """Returns (reply_text, confidence_percent)."""
    cleaned = user_message.lower().strip()
    X = vectorizer.transform([cleaned])
    scores = model.decision_function(X)[0]
    predicted_tag = model.predict(X)[0]
    top_score = max(scores)

    # Sigmoid on the top decision score gives a more honest confidence read than
    # softmax across many classes (which dilutes as intents grow).
    confidence_pct = round(100 / (1 + np.exp(-3 * top_score)), 1)

    if top_score < CONFIDENCE_THRESHOLD:
        reply = ("I'm not sure I understood that. Could you rephrase, or ask about "
                 "admissions, courses, fees, hostel, library, exams, or placements?")
        predicted_tag = "unrecognized"
    else:
        reply = random.choice(responses[predicted_tag])

    log_row(ANALYTICS_LOG, [datetime.datetime.now().isoformat(), user_message, predicted_tag, confidence_pct],
            ["timestamp", "question", "predicted_intent", "confidence_pct"])

    return reply, confidence_pct


# ---------------- STYLING ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fredoka:wght@500;600;700&family=Manrope:wght@400;500;600;700&display=swap');

html, body, [class*="css"]  {
    font-family: 'Manrope', sans-serif;
}

.stApp {
    background: linear-gradient(160deg, #1a1330 0%, #2b1a4e 35%, #24215c 65%, #3b1a45 100%);
}

#MainMenu, footer, header {visibility: hidden;}

.necn-header {
    text-align: center;
    padding: 1.2rem 0 0.4rem 0;
}

.necn-title {
    font-family: 'Fredoka', sans-serif;
    font-weight: 700;
    font-size: 2.6rem;
    margin: 0;
    background: linear-gradient(90deg, #7f5af0, #4f6ef7, #f368e0);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: 0.5px;
}

.necn-subtitle {
    font-family: 'Manrope', sans-serif;
    color: #cbb8f0;
    font-size: 0.95rem;
    margin-top: 0.3rem;
}

.chat-row {
    display: flex;
    margin: 0.5rem 0 0.1rem 0;
    align-items: flex-end;
}
.chat-row.bot { justify-content: flex-start; }
.chat-row.user { justify-content: flex-end; }

.avatar {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.05rem;
    flex-shrink: 0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.25);
}
.avatar.bot {
    background: linear-gradient(135deg, #4f6ef7, #7f5af0);
    margin-right: 8px;
}
.avatar.user {
    background: linear-gradient(135deg, #f368e0, #7f5af0);
    margin-left: 8px;
}

.bubble {
    padding: 0.65rem 1rem;
    border-radius: 18px;
    max-width: 72%;
    font-size: 0.96rem;
    line-height: 1.45;
    box-shadow: 0 3px 10px rgba(0,0,0,0.2);
}
.bubble.bot {
    background: linear-gradient(135deg, #342866, #3a3b8f);
    color: #f1ecff;
    border-bottom-left-radius: 4px;
}
.bubble.user {
    background: linear-gradient(135deg, #b93b8f, #7f3ec9);
    color: #ffffff;
    border-bottom-right-radius: 4px;
}

.meta-row {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.72rem;
    color: #9a8cc9;
    margin: 0.15rem 0 0.4rem 44px;
}
.meta-row.user {
    justify-content: flex-end;
    margin: 0.15rem 44px 0.4rem 0;
    color: #d9a8d0;
}
.confidence-tag {
    background: rgba(127, 90, 240, 0.25);
    padding: 1px 8px;
    border-radius: 10px;
    font-weight: 600;
}

.typing-dots {
    display: inline-flex;
    align-items: center;
    gap: 4px;
}
.typing-dots span {
    width: 7px;
    height: 7px;
    background: #f1ecff;
    border-radius: 50%;
    display: inline-block;
    animation: bounce 1.2s infinite ease-in-out;
}
.typing-dots span:nth-child(2) { animation-delay: 0.15s; }
.typing-dots span:nth-child(3) { animation-delay: 0.3s; }
@keyframes bounce {
    0%, 60%, 100% { transform: translateY(0); opacity: 0.6; }
    30% { transform: translateY(-6px); opacity: 1; }
}

div[data-testid="stButton"] button {
    background: linear-gradient(135deg, #4f6ef7, #7f5af0) !important;
    color: white !important;
    border: none !important;
    border-radius: 14px !important;
    font-family: 'Manrope', sans-serif !important;
    font-size: 0.82rem !important;
    padding: 0.35rem 0.9rem !important;
    min-width: 3rem;
    white-space: nowrap;
    transition: transform 0.15s ease;
}
div[data-testid="stButton"] button:hover {
    transform: translateY(-2px);
    background: linear-gradient(135deg, #7f5af0, #f368e0) !important;
}

.reset-btn button {
    background: linear-gradient(135deg, #b93b8f, #7f3ec9) !important;
}

@media (max-width: 600px) {
    .necn-title { font-size: 1.9rem; }
    .necn-subtitle { font-size: 0.82rem; }
    .bubble { max-width: 85%; font-size: 0.88rem; }
    .avatar { width: 28px; height: 28px; font-size: 0.9rem; }
}
</style>
""", unsafe_allow_html=True)


def render_bubble(role: str, text: str, timestamp: str = "", confidence=None):
    if role == "assistant":
        st.markdown(f"""
        <div class="chat-row bot">
            <div class="avatar bot">🤖</div>
            <div class="bubble bot">{text}</div>
        </div>
        """, unsafe_allow_html=True)
        conf_html = f'<span class="confidence-tag">Confidence: {confidence}%</span>' if confidence is not None else ""
        st.markdown(f"""
        <div class="meta-row">{timestamp} {conf_html}</div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="chat-row user">
            <div class="bubble user">{text}</div>
            <div class="avatar user">🧑‍🎓</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(f"""
        <div class="meta-row user">{timestamp}</div>
        """, unsafe_allow_html=True)


def now_str():
    return datetime.datetime.now().strftime("%I:%M %p")


def handle_user_message(text: str):
    st.session_state.messages.append({"role": "user", "content": text, "time": now_str()})

    reply, confidence = get_response(text)

    # Typing delay scales gently with reply length for a more natural feel
    delay = min(1.8, 0.5 + len(reply) / 220)
    st.session_state.pending_reply = {"text": reply, "confidence": confidence, "delay": delay}


# ---------------- UI ----------------

header_col, reset_col = st.columns([5, 1])
with header_col:
    st.markdown("""
    <div class="necn-header">
        <div class="necn-title">🎓 NECN FAQ's Chatbot</div>
        <div class="necn-subtitle">Ask me about admissions, courses, fees, hostel, library, exams, placements, and more.</div>
    </div>
    """, unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! I'm the NECN FAQ's Chatbot. How can I help you today?", "time": now_str()}
    ]
if "pending_reply" not in st.session_state:
    st.session_state.pending_reply = None
if "feedback_given" not in st.session_state:
    st.session_state.feedback_given = {}

with reset_col:
    st.markdown('<div class="reset-btn">', unsafe_allow_html=True)
    if st.button("🔄 New Chat"):
        st.session_state.messages = [
            {"role": "assistant", "content": "Hi! I'm the NECN FAQ's Chatbot. How can I help you today?", "time": now_str()}
        ]
        st.session_state.pending_reply = None
        st.session_state.feedback_given = {}
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

# Quick question chips
st.markdown("<div style='margin: 0.4rem 0 0.6rem 0;'></div>", unsafe_allow_html=True)
chip_cols = st.columns(len(QUICK_QUESTIONS))
for i, q in enumerate(QUICK_QUESTIONS):
    with chip_cols[i]:
        if st.button(q, key=f"chip_{i}"):
            handle_user_message(q)
            st.rerun()

chat_container = st.container()
with chat_container:
    for idx, msg in enumerate(st.session_state.messages):
        render_bubble(msg["role"], msg["content"], msg.get("time", ""), msg.get("confidence"))

        if msg["role"] == "assistant" and idx > 0:
            fb_key = f"fb_{idx}"
            if fb_key not in st.session_state.feedback_given:
                fcol1, fcol2, _ = st.columns([1, 1, 6])
                with fcol1:
                    if st.button("👍", key=f"up_{idx}"):
                        st.session_state.feedback_given[fb_key] = "up"
                        log_row(FEEDBACK_LOG,
                                [datetime.datetime.now().isoformat(), msg["content"], "up"],
                                ["timestamp", "response", "feedback"])
                        st.rerun()
                with fcol2:
                    if st.button("👎", key=f"down_{idx}"):
                        st.session_state.feedback_given[fb_key] = "down"
                        log_row(FEEDBACK_LOG,
                                [datetime.datetime.now().isoformat(), msg["content"], "down"],
                                ["timestamp", "response", "feedback"])
                        st.rerun()
            else:
                fb_icon = "👍 Thanks for the feedback!" if st.session_state.feedback_given[fb_key] == "up" else "👎 Noted, thanks!"
                st.markdown(f"<div class='meta-row'>{fb_icon}</div>", unsafe_allow_html=True)

    # If there's a pending reply, show typing animation then reveal it
    if st.session_state.pending_reply is not None:
        typing_placeholder = st.empty()
        typing_placeholder.markdown("""
        <div class="chat-row bot">
            <div class="avatar bot">🤖</div>
            <div class="bubble bot"><span class="typing-dots"><span></span><span></span><span></span></span></div>
        </div>
        """, unsafe_allow_html=True)
        time.sleep(st.session_state.pending_reply["delay"])
        typing_placeholder.empty()

        pending = st.session_state.pending_reply
        st.session_state.messages.append({
            "role": "assistant",
            "content": pending["text"],
            "time": now_str(),
            "confidence": pending["confidence"],
        })
        st.session_state.pending_reply = None
        st.rerun()

# Auto-scroll to the latest message
st.markdown("""
<div id="scroll-anchor"></div>
<script>
    var anchor = window.parent.document.getElementById("scroll-anchor");
    if (anchor) { anchor.scrollIntoView({behavior: "smooth", block: "end"}); }
</script>
""", unsafe_allow_html=True)

user_input = st.chat_input("Type your question here...")

if user_input:
    handle_user_message(user_input)
    st.rerun()


