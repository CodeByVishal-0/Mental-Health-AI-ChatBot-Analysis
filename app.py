import os
import sqlite3
import json
import pickle
from flask import Flask, render_template, request, jsonify, redirect, session
from groq import Groq

 
# APP CONFIG
 

app = Flask(__name__)
app.secret_key = "mental_health_secret_key"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(BASE_DIR, "chat.db")

#   ---- GROQ CONFIG   ----

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    raise RuntimeError("Set GROQ_API_KEY environment variable")

groq_client = Groq(api_key=GROQ_API_KEY)
GROQ_MODEL = "llama-3.3-70b-versatile"

#   ---- CRISIS   ----

CRISIS_WORDS = [
    "suicide", "kill myself", "end my life", "hurt myself",
    "i want to die", "no reason to live", "better off dead"
]

EMERGENCY_NUMBERS = {
    "US": "911",
    "CA": "911",
    "UK": "999",
    "GB": "999",
    "IN": "112",
    "AU": "000",
    "NZ": "111",
    "DE": "112",
    "FR": "112",
    "IT": "112",
    "ES": "112",
    "JP": "110 / 119",
    "UNKNOWN": "your local emergency number"
}

 
# LOAD ML EMOTION MODEL
 

MODEL_PATH = os.path.join(BASE_DIR, "emotion_model.pkl")
if not os.path.exists(MODEL_PATH):
    raise RuntimeError("emotion_model.pkl not found")

with open(MODEL_PATH, "rb") as f:
    vectorizer, emotion_model = pickle.load(f)

 
# DATABASE INIT
 

def init_db():
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS user_profile (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            full_name TEXT,
            dob TEXT,
            email TEXT,
            country TEXT,
            emergency_name TEXT,
            emergency_phone TEXT,
            emergency_relation TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS mood_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            mood TEXT,
            sentiment_score REAL,
            created_at DATE DEFAULT CURRENT_DATE
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            role TEXT,
            message TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()

init_db()

 
# ML EMOTION DETECTION
 

def detect_mood(text):
    X = vectorizer.transform([text])
    emotion = emotion_model.predict(X)[0].lower()

    if emotion == "fear":
        emotion = "anxious"

    score_map = {
        "happy": 0.7,
        "love": 0.8,
        "surprise": 0.3,
        "sad": -0.7,
        "anxious": -0.6,
        "anger": -0.8
    }

    return emotion.capitalize(), score_map.get(emotion, 0.0)

 
# AUTH & PROFILE
 
def get_recent_conversation(username, limit=8):
    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()
    cur.execute("""
        SELECT role, message
        FROM chat_history
        WHERE username=?
        ORDER BY created_at DESC
        LIMIT ?
    """, (username, limit))
    rows = cur.fetchall()
    conn.close()

    rows.reverse()

    messages = []
    for role, msg in rows:
        if role == "bot":
            messages.append({"role": "assistant", "content": msg})
        else:
            messages.append({"role": "user", "content": msg})

    return messages

@app.route("/", methods=["GET", "POST"])
def login():
    error = None
    if request.method == "POST":
        conn = sqlite3.connect(DB_NAME)
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (request.form["username"], request.form["password"])
        )
        user = cur.fetchone()
        conn.close()

        if user:
            session["user"] = request.form["username"]
            return redirect("/chatbot")
        else:
            error = "Invalid username or password"

    return render_template("login.html", error=error)


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        try:
            conn = sqlite3.connect(DB_NAME)
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO users (username, password) VALUES (?, ?)",
                (request.form["username"], request.form["password"])
            )
            conn.commit()
            conn.close()
            return redirect("/")
        except sqlite3.IntegrityError:
            return "User already exists"

    return render_template("register.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")


@app.route("/profile", methods=["GET", "POST"])
def profile():
    if "user" not in session:
        return redirect("/")

    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    if request.method == "POST":
        cur.execute("""
            INSERT INTO user_profile
            (username, full_name, dob, email, country,
             emergency_name, emergency_phone, emergency_relation)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(username) DO UPDATE SET
                full_name=excluded.full_name,
                dob=excluded.dob,
                email=excluded.email,
                country=excluded.country,
                emergency_name=excluded.emergency_name,
                emergency_phone=excluded.emergency_phone,
                emergency_relation=excluded.emergency_relation
        """, (
            session["user"],
            request.form.get("full_name"),
            request.form.get("dob"),
            request.form.get("email"),
            request.form.get("country"),
            request.form.get("emergency_name"),
            request.form.get("emergency_phone"),
            request.form.get("emergency_relation")
        ))
        conn.commit()

    cur.execute("""
        SELECT full_name, dob, email, country,
               emergency_name, emergency_phone, emergency_relation
        FROM user_profile WHERE username=?
    """, (session["user"],))

    profile = cur.fetchone()
    conn.close()

    return render_template("profile.html", profile=profile)

 
# CHAT UI & ANALYTICS
 

@app.route("/chatbot")
def chatbot():
    if "user" not in session:
        return redirect("/")
    return render_template("chatbot.html", user=session["user"])


@app.route("/chat_analytics")
def chat_analytics():
    if "user" not in session:
        return redirect("/")

    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    cur.execute("SELECT COUNT(*) FROM chat_history WHERE username=?", (session["user"],))
    total_msgs = cur.fetchone()[0]

    cur.execute("""
        SELECT role, COUNT(*)
        FROM chat_history
        WHERE username=?
        GROUP BY role
    """, (session["user"],))
    role_counts = dict(cur.fetchall())

    cur.execute("""
        SELECT DATE(created_at), COUNT(*)
        FROM chat_history
        WHERE username=?
        GROUP BY DATE(created_at)
        ORDER BY DATE(created_at)
    """, (session["user"],))
    daily_msgs = cur.fetchall()

    conn.close()

    return render_template(
        "chat_analytics.html",
        total_msgs=total_msgs,
        role_counts=role_counts,
        daily_msgs=json.dumps(daily_msgs),
        active_days=len(daily_msgs)
    )

 
# CHAT API
 

@app.route("/chat", methods=["POST"])
def chat():
    if "user" not in session:
        return jsonify({"reply": "Session expired.", "mood": "Neutral"})

    user_msg = request.json["message"]

    #   CRISIS HANDLING  
    if any(word in user_msg.lower() for word in CRISIS_WORDS):
        conn = sqlite3.connect(DB_NAME)
        cur = conn.cursor()
        cur.execute("""
            SELECT country, emergency_name, emergency_phone
            FROM user_profile WHERE username=?
        """, (session["user"],))
        profile = cur.fetchone()
        conn.close()

        country = profile[0] if profile and profile[0] else "UNKNOWN"
        emergency = EMERGENCY_NUMBERS.get(country, EMERGENCY_NUMBERS["UNKNOWN"])

        contact_msg = ""
        if profile and profile[1] and profile[2]:
            contact_msg = f"\n\nYou may also contact {profile[1]} at {profile[2]}."

        return jsonify({
            "reply": (
                "I'm really concerned about your safety.\n\n"
                f"Please contact emergency services immediately "
                f"(Emergency number: {emergency})."
                f"{contact_msg}\n\n"
                "You are not alone, and support is available."
            ),
            "mood": "Anxious"
        })

    #   NORMAL FLOW  
    mood, score = detect_mood(user_msg)

    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    cur.execute(
        "INSERT INTO chat_history (username, role, message) VALUES (?, ?, ?)",
        (session["user"], "user", user_msg)
    )

    cur.execute(
        "INSERT INTO mood_logs (username, mood, sentiment_score) VALUES (?, ?, ?)",
        (session["user"], mood, score)
    )

    conn.commit()
    conn.close()

    # 🧠 Memory
    conversation = get_recent_conversation(session["user"])

    messages = [
        {
            "role": "system",
            "content": (
                "You are a calm, empathetic mental health assistant. "
                "Use previous messages to ask thoughtful, specific follow-up questions. "
                "Do not repeat advice. Build on what the user has shared."
            )
        }
    ] + conversation + [
        {"role": "user", "content": user_msg}
    ]

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.7
    )

    bot_reply = response.choices[0].message.content.strip()

    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO chat_history (username, role, message) VALUES (?, ?, ?)",
        (session["user"], "bot", bot_reply)
    )
    conn.commit()
    conn.close()

    return jsonify({"reply": bot_reply, "mood": mood})
 
# HISTORY & DASHBOARD
 

@app.route("/history")
def history():
    if "user" not in session:
        return jsonify([])

    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()
    cur.execute("""
        SELECT role, message
        FROM chat_history
        WHERE username=?
        ORDER BY created_at
        LIMIT 100
    """, (session["user"],))
    rows = cur.fetchall()
    conn.close()

    return jsonify(rows)


@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")

    conn = sqlite3.connect(DB_NAME)
    cur = conn.cursor()

    cur.execute("""
        SELECT created_at, AVG(sentiment_score)
        FROM mood_logs
        WHERE username=?
        GROUP BY created_at
        ORDER BY created_at
    """, (session["user"],))
    daily_sentiment = cur.fetchall()

    cur.execute("""
        SELECT mood, COUNT(*)
        FROM mood_logs
        WHERE username=?
        GROUP BY mood
    """, (session["user"],))
    emotion_counts = cur.fetchall()

    cur.execute("""
        SELECT mood
        FROM mood_logs
        WHERE username=?
        GROUP BY mood
        ORDER BY COUNT(*) DESC
        LIMIT 1
    """, (session["user"],))
    most_common = cur.fetchone()
    most_common_mood = most_common[0] if most_common else "Neutral"

    cur.execute("""
        SELECT sentiment_score
        FROM mood_logs
        WHERE username=?
    """, (session["user"],))
    scores = [row[0] for row in cur.fetchall()]

    if len(scores) > 1:
        mean = sum(scores) / len(scores)
        variance = sum((x - mean) ** 2 for x in scores) / len(scores)
        stability_score = round(1 / (1 + variance), 2)
    else:
        stability_score = 1.0

    negative_days = sum(1 for s in scores if s <= -0.6)

    conn.close()

    return render_template(
        "dashboard.html",
        daily_sentiment=json.dumps(daily_sentiment),
        emotion_counts=json.dumps(emotion_counts),
        most_common_mood=most_common_mood,
        stability_score=stability_score,
        negative_days=negative_days
    )

 
# RUN
 

if __name__ == "__main__":
    app.run(debug=True)
