"""
app.py
Streamlit chat interface for the NECN FAQ Assistant.
Loads the trained TF-IDF + Linear SVM model, predicts the best-matching intent
for each message, and returns a relevant response.

Features:
- Clean light theme (navy + mint) with rounded chat bubbles and avatars
- Voice assistant: speak your question (mic -> speech-to-text) and hear the
  answer read aloud (text-to-speech)
- Animated typing indicator
- Quick-question pills
- Confidence score on each reply, "Out of scope" tag for unknown questions
- Thumbs up/down feedback logging (feedback_log.csv)
- Message timestamps, New Chat button
- Usage analytics logging (analytics_log.csv)
- Mobile-friendly layout
"""

import csv
import datetime
import hashlib
import html
import io
import os
import random
import time

import joblib
import numpy as np
import streamlit as st

try:
    import speech_recognition as sr
    STT_OK = True
except Exception:  # library missing -> voice input simply hidden
    STT_OK = False

try:
    from gtts import gTTS
    TTS_OK = True
except Exception:
    TTS_OK = False

st.set_page_config(page_title="NECN FAQ Assistant", page_icon="🎓", layout="centered",
                   initial_sidebar_state="collapsed")

FEEDBACK_LOG = "feedback_log.csv"
ANALYTICS_LOG = "analytics_log.csv"
CONFIDENCE_THRESHOLD = -0.3

QUICK_QUESTIONS = [
    "Admissions process",
    "Fee structure",
    "Hostel facilities",
    "Placement details",
    "Library timings",
]

GREETING = "Hi! I'm the NECN FAQ Assistant. How can I help you today?"
FALLBACK = ("I'm focused on NECN admissions, fees, hostel, exams and campus FAQs. "
            "Try asking about fee deadlines, hostel rules, or placements.")


@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    responses = joblib.load("responses.pkl")
    return model, vectorizer, responses


model, vectorizer, responses = load_artifacts()


def log_row(path, row, header):
    file_exists = os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(header)
        writer.writerow(row)


def get_response(user_message: str):
    """Returns (reply_text, confidence_percent, out_of_scope)."""
    cleaned = user_message.lower().strip()
    X = vectorizer.transform([cleaned])
    scores = model.decision_function(X)[0]
    predicted_tag = model.predict(X)[0]
    top_score = max(scores)

    # Sigmoid on the top decision score gives a more honest confidence read than
    # softmax across many classes (which dilutes as intents grow).
    confidence_pct = round(100 / (1 + np.exp(-3 * top_score)), 1)

    out_of_scope = top_score < CONFIDENCE_THRESHOLD
    if out_of_scope:
        reply = FALLBACK
        predicted_tag = "unrecognized"
    else:
        reply = random.choice(responses[predicted_tag])

    log_row(ANALYTICS_LOG,
            [datetime.datetime.now().isoformat(), user_message, predicted_tag, confidence_pct],
            ["timestamp", "question", "predicted_intent", "confidence_pct"])
    return reply, confidence_pct, out_of_scope


# ---------------- VOICE ----------------

def transcribe(audio_file):
    """Speech -> text using Google's free web speech API. Returns (text, error)."""
    if not STT_OK:
        return None, "Voice input isn't available right now. Please type your question."
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(audio_file.getvalue())) as source:
            data = recognizer.record(source)
        return recognizer.recognize_google(data, language="en-IN"), None
    except sr.UnknownValueError:
        return None, "I couldn't catch that. Please try again, a little closer to the mic."
    except sr.RequestError:
        return None, "The speech service can't be reached right now. You can type your question instead."
    except Exception:
        return None, "Something went wrong while reading the audio. Please try again."


@st.cache_data(show_spinner=False, max_entries=64)
def speak(text: str):
    """Text -> spoken mp3 bytes (Indian-English voice). Returns None on failure."""
    if not TTS_OK:
        return None
    try:
        buf = io.BytesIO()
        gTTS(text=text[:500], lang="en", tld="co.in").write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None


# ---------------- STYLING ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #002a92;
    --mint: #56f8e0;
    --teal: #00756b;
    --page: #fbf8ff;
    --bot: #efedf8;
    --pill: #e9e7f2;
    --ink: #1b1b24;
    --muted: #55566a;
}

html, body, [class*="css"], .stApp, button, input, textarea {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}
.stApp { background: var(--page); color: var(--ink); }
#MainMenu, footer, header { visibility: hidden; }
.block-container { max-width: 760px; padding-top: 1rem; padding-bottom: 6rem; }

/* header */
.necn-header { display: flex; align-items: center; gap: 14px; padding: 0.3rem 0 0.6rem 0; }
.logo {
    width: 46px; height: 46px; border-radius: 50%; background: var(--navy);
    display: flex; align-items: center; justify-content: center; flex-shrink: 0;
}
.necn-title { font-weight: 800; font-size: 1.35rem; color: var(--ink); line-height: 1.2; }
.necn-subtitle { color: var(--teal); font-size: 0.92rem; font-weight: 500; }
[data-testid="stHorizontalBlock"]:has(.necn-header) { flex-wrap: nowrap !important; align-items: center; }
[data-testid="stHorizontalBlock"]:has(.necn-header) > div:first-child { min-width: 0 !important; flex: 1 1 auto !important; }
[data-testid="stHorizontalBlock"]:has(.necn-header) > div:last-child { min-width: 46px !important; width: 46px !important; flex: 0 0 46px !important; }

/* chat rows */
.chat-row { display: flex; margin: 0.9rem 0 0.1rem 0; align-items: flex-end; }
.chat-row.bot { justify-content: flex-start; }
.chat-row.user { justify-content: flex-end; }

.avatar {
    width: 36px; height: 36px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.05rem; flex-shrink: 0;
}
.avatar.bot { background: #e9e7f4; margin-right: 10px; }
.avatar.user { background: var(--mint); margin-left: 10px; }

.bubble {
    padding: 0.8rem 1.1rem; border-radius: 22px; max-width: 76%;
    font-size: 1rem; line-height: 1.55; word-wrap: break-word;
}
.bubble.bot { background: var(--bot); color: var(--ink); border-bottom-left-radius: 8px; }
.bubble.user { background: var(--navy); color: #fff; border-bottom-right-radius: 8px; }

.meta-row {
    display: flex; align-items: center; gap: 10px; font-size: 0.82rem;
    color: var(--muted); margin: 0.35rem 0 0.1rem 46px; flex-wrap: wrap;
}
.meta-row.user { justify-content: flex-end; margin: 0.35rem 46px 0.1rem 0; }
.confidence-tag {
    background: var(--mint); color: var(--teal); padding: 3px 12px;
    border-radius: 999px; font-weight: 700;
}
.oos-tag {
    background: var(--pill); color: var(--muted); padding: 3px 12px;
    border-radius: 999px; font-weight: 700;
}
.voice-tag { font-size: 0.9rem; }

/* typing dots */
.typing-dots { display: inline-flex; align-items: center; gap: 4px; padding: 2px 0; }
.typing-dots span {
    width: 7px; height: 7px; background: var(--muted); border-radius: 50%;
    display: inline-block; animation: bounce 1.2s infinite ease-in-out;
}
.typing-dots span:nth-child(2) { animation-delay: 0.15s; }
.typing-dots span:nth-child(3) { animation-delay: 0.3s; }
@keyframes bounce {
    0%, 60%, 100% { transform: translateY(0); opacity: 0.5; }
    30% { transform: translateY(-5px); opacity: 1; }
}

/* buttons / pills / controls */
div[data-testid="stButton"] button {
    background: #fff !important; color: var(--navy) !important;
    border: 1px solid #d9d6ea !important; border-radius: 999px !important;
    font-weight: 600 !important; min-width: 2.6rem; white-space: nowrap;
}
div[data-testid="stButton"] button:hover { border-color: var(--navy) !important; }
[data-testid="stPills"] button {
    border-radius: 999px !important; border: 1px solid #d9d6ea !important;
    background: #fff !important; color: var(--navy) !important; font-weight: 600 !important;
}
[data-testid="stPills"] button[aria-checked="true"], [data-testid="stPills"] button[kind="pillsActive"] {
    background: var(--navy) !important; color: #fff !important;
}
[data-testid="stExpander"] { background: #fff; border: 1px solid #e3e0f1; border-radius: 16px; }

/* chat input */
[data-testid="stChatInput"] { border-radius: 999px !important; border: 1px solid #d9d6ea; background: #fff; }
[data-testid="stChatInput"] textarea { color: var(--ink) !important; }
[data-testid="stChatInputSubmitButton"], [data-testid="stChatInput"] button {
    background: var(--navy) !important; color: #fff !important; border-radius: 50% !important;
}
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: var(--page) !important; }

/* the admin page exists at /Admin (password protected); hide the page navigation from students */
[data-testid="stSidebar"], [data-testid="stSidebarNav"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }

@media (max-width: 600px) {
    .necn-title { font-size: 1.15rem; }
    .necn-subtitle { font-size: 0.82rem; }
    .bubble { max-width: 82%; font-size: 0.95rem; }
}
</style>
""", unsafe_allow_html=True)


# ---------------- HELPERS ----------------

LOGO_SVG = ('<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" '
            'stroke-linecap="round" stroke-linejoin="round"><path d="M22 10 12 5 2 10l10 5 10-5z"/>'
            '<path d="M6 12v5c3 2 9 2 12 0v-5"/></svg>')


def now_str():
    return datetime.datetime.now().strftime("%I:%M %p")


def render_bubble(msg: dict):
    text = html.escape(msg["content"])
    ts = msg.get("time", "")
    if msg["role"] == "assistant":
        st.markdown(f"""
        <div class="chat-row bot">
            <div class="avatar bot">🤖</div>
            <div class="bubble bot">{text}</div>
        </div>""", unsafe_allow_html=True)
        if msg.get("oos"):
            tag = '<span class="oos-tag">Out of scope</span>'
        elif msg.get("confidence") is not None:
            tag = f'<span class="confidence-tag">Confidence: {msg["confidence"]}%</span>'
        else:
            tag = ""
        st.markdown(f'<div class="meta-row">{ts} {tag}</div>', unsafe_allow_html=True)
    else:
        mic = '<span class="voice-tag">🎤</span>' if msg.get("voice") else ""
        st.markdown(f"""
        <div class="chat-row user">
            <div class="bubble user">{text}</div>
            <div class="avatar user">👤</div>
        </div>""", unsafe_allow_html=True)
        st.markdown(f'<div class="meta-row user">{mic} {ts}</div>', unsafe_allow_html=True)


def handle_user_message(text: str, voice: bool = False):
    st.session_state.messages.append(
        {"role": "user", "content": text, "time": now_str(), "voice": voice})
    reply, confidence, oos = get_response(text)
    delay = min(1.6, 0.5 + len(reply) / 240)
    st.session_state.pending_reply = {"text": reply, "confidence": confidence, "oos": oos, "delay": delay}


def reset_chat():
    st.session_state.messages = [{"role": "assistant", "content": GREETING, "time": now_str()}]
    st.session_state.pending_reply = None
    st.session_state.feedback_given = {}
    st.session_state.chat_id += 1
    st.session_state.audio_n += 1
    st.session_state.pop("tts_audio", None)


# ---------------- STATE ----------------

ss = st.session_state
ss.setdefault("messages", [{"role": "assistant", "content": GREETING, "time": now_str()}])
ss.setdefault("pending_reply", None)
ss.setdefault("feedback_given", {})
ss.setdefault("chat_id", 0)
ss.setdefault("pills_n", 0)
ss.setdefault("audio_n", 0)
ss.setdefault("last_audio_hash", None)

# ---------------- UI ----------------

head_col, reset_col = st.columns([8, 1])
with head_col:
    st.markdown(f"""
    <div class="necn-header">
        <div class="logo">{LOGO_SVG}</div>
        <div>
            <div class="necn-title">NECN FAQ Assistant</div>
            <div class="necn-subtitle">Admissions, Fees &amp; Campus Help</div>
        </div>
    </div>""", unsafe_allow_html=True)
with reset_col:
    if st.button("↻", key="reset", help="Start a new chat"):
        reset_chat()
        st.rerun()

# Quick questions
choice = st.pills("Quick questions", QUICK_QUESTIONS, selection_mode="single",
                  key=f"pills_{ss.pills_n}", label_visibility="collapsed")
if choice:
    handle_user_message(choice)
    ss.pills_n += 1
    st.rerun()

# Voice assistant panel
voice_available = (STT_OK or TTS_OK) and hasattr(st, "audio_input")
if voice_available:
    with st.expander("🎤 Voice assistant — speak your question"):
        speak_replies = st.toggle("🔊 Read answers aloud", value=True, disabled=not TTS_OK, key="speak_replies")
        if STT_OK:
            audio = st.audio_input("Tap the mic, ask your question, then tap stop",
                                   key=f"audio_{ss.audio_n}")
            if audio is not None:
                digest = hashlib.md5(audio.getvalue()).hexdigest()
                if digest != ss.last_audio_hash:
                    ss.last_audio_hash = digest
                    with st.spinner("Listening…"):
                        heard, err = transcribe(audio)
                    if heard:
                        handle_user_message(heard, voice=True)
                        ss.audio_n += 1  # clears the recorder for the next question
                        st.rerun()
                    else:
                        st.warning(err)
        st.caption("Voice works best in English. Your browser will ask for microphone permission.")
else:
    speak_replies = False

# Chat history
chat_container = st.container()
with chat_container:
    for idx, msg in enumerate(ss.messages):
        render_bubble(msg)

        if msg["role"] == "assistant" and idx > 0:
            fb_key = f"fb_{ss.chat_id}_{idx}"
            rating = st.feedback("thumbs", key=f"fbw_{ss.chat_id}_{idx}")
            if rating is not None and fb_key not in ss.feedback_given:
                ss.feedback_given[fb_key] = "up" if rating == 1 else "down"
                log_row(FEEDBACK_LOG,
                        [datetime.datetime.now().isoformat(), msg["content"], ss.feedback_given[fb_key]],
                        ["timestamp", "response", "feedback"])

    # Reveal pending reply after the typing animation
    if ss.pending_reply is not None:
        typing = st.empty()
        typing.markdown("""
        <div class="chat-row bot">
            <div class="avatar bot">🤖</div>
            <div class="bubble bot"><span class="typing-dots"><span></span><span></span><span></span></span></div>
        </div>""", unsafe_allow_html=True)

        pending = ss.pending_reply
        if ss.get("speak_replies", True) and voice_available:
            audio_bytes = speak(pending["text"])
            if audio_bytes:
                ss.tts_audio = audio_bytes
        time.sleep(pending["delay"])
        typing.empty()

        ss.messages.append({
            "role": "assistant", "content": pending["text"], "time": now_str(),
            "confidence": pending["confidence"], "oos": pending["oos"],
        })
        ss.pending_reply = None
        st.rerun()

# Play the spoken answer once (autoplay), right after it was generated
tts_audio = ss.pop("tts_audio", None)
if tts_audio:
    st.audio(tts_audio, format="audio/mp3", autoplay=True)

user_input = st.chat_input("Type your question here...")
if user_input:
    handle_user_message(user_input)
    st.rerun()
