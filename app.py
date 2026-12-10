import os
import html
import random
import sqlite3
from datetime import datetime
import requests
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(page_title="StudyIQ AI - Live Academic Platform", page_icon="🎓", layout="wide")
DB_FILE = "studyiq_records.db"

def get_secret(key_name):
    try:
        return st.secrets.get(key_name, "")
    except Exception:
        return ""

# --- SQLite Database ---
def init_db():
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS student_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                roll_no TEXT, name TEXT, studytime INTEGER, failures INTEGER,
                absences INTEGER, freetime INTEGER, goout INTEGER, health INTEGER,
                g1 INTEGER, g2 INTEGER, quiz_score REAL, predicted_g3 REAL,
                risk_status TEXT, created_at TEXT
            )
        """)
        cols = [r[1] for r in conn.execute("PRAGMA table_info(student_predictions)").fetchall()]
        if "quiz_score" not in cols:
            conn.execute("ALTER TABLE student_predictions ADD COLUMN quiz_score REAL DEFAULT 0")
        conn.commit()

def save_student_record(roll_no, name, studytime, failures, absences, freetime, goout, health, g1, g2, quiz_score, pred, status):
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("""
            INSERT INTO student_predictions
            (roll_no, name, studytime, failures, absences, freetime, goout, health, g1, g2, quiz_score, predicted_g3, risk_status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (roll_no, name, studytime, failures, absences, freetime, goout, health,
              g1, g2, round(quiz_score, 1), round(pred, 2), status, datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        conn.commit()

def load_saved_records():
    with sqlite3.connect(DB_FILE) as conn:
        return pd.read_sql_query("SELECT * FROM student_predictions ORDER BY id DESC", conn)

def clear_all_records():
    with sqlite3.connect(DB_FILE) as conn:
        conn.execute("DELETE FROM student_predictions")
        conn.commit()

init_db()

# --- API 1: OpenTDB Live Diagnostic Quiz API ---
def fetch_live_quiz(category_id):
    url = f"https://opentdb.com/api.php?amount=5&category={category_id}&type=multiple"
    try:
        data = requests.get(url, timeout=10).json()
        if data.get("response_code") != 0:
            return None, "Quiz API abhi busy hai, 5 seconds baad try karein."
        qs = []
        for item in data["results"]:
            correct = html.unescape(item["correct_answer"])
            opts = [html.unescape(a) for a in item["incorrect_answers"]] + [correct]
            random.shuffle(opts)
            qs.append({"question": html.unescape(item["question"]), "options": opts, "correct": correct})
        return qs, None
    except Exception as e:
        return None, f"API Error: {e}"

# --- API 2: Smart Generative AI REST API (Auto-detects Groq & Gemini models) ---
def call_ai_mentor(provider, api_key, prompt):
    api_key = (api_key or "").strip()
    if not api_key:
        return "⚠️ Kripya left sidebar mein apni Free Gemini ya Groq API Key dalein."

    if api_key.startswith("gsk_") or provider == "Groq (Llama 3.3)":
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {"model": "llama-3.3-70b-versatile", "messages": [{"role": "user", "content": prompt}], "temperature": 0.7}
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=25)
            data = r.json()
            if r.status_code != 200:
                return f"Groq Error ({r.status_code}): {data.get('error', {}).get('message', r.text)}"
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            return f"Connection Error: {e}"

    candidate_models = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-pro"]
    try:
        list_r = requests.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}", timeout=10)
        if list_r.status_code == 200:
            avail = [
                m["name"].replace("models/", "")
                for m in list_r.json().get("models", [])
                if "generateContent" in m.get("supportedGenerationMethods", []) and "flash" in m["name"].lower()
            ]
            if avail:
                candidate_models = avail + candidate_models
        elif list_r.status_code in (400, 401, 403):
            return f"Gemini Key Error: {list_r.json().get('error', {}).get('message', list_r.text)}"
    except Exception:
        pass

    last_err = "Unknown error"
    for model_name in dict.fromkeys(candidate_models):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            r = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=25)
            data = r.json()
            if r.status_code == 200:
                return data["candidates"][0]["content"]["parts"][0]["text"]
            last_err = f"{model_name} -> {data.get('error', {}).get('message', r.text)}"
        except Exception as e:
            last_err = str(e)
    return f"Gemini Error: {last_err}"

# --- Session State ---
for k, v in {"quiz_questions": [], "quiz_score": None, "ai_plan": "", "chat_history": [], "student_ctx": "No prediction run yet."}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# --- Load Dataset & Train 4 ML Models ---
if not os.path.exists("student-mat.csv"):
    st.error("'student-mat.csv' folder mein nahi mili!")
    st.stop()

df = pd.read_csv("student-mat.csv", sep=None, engine="python")
features = ["studytime", "failures", "absences", "freetime", "goout", "health", "G1", "G2"]
target = "G3"

@st.cache_resource
def train_models(data):
    X, y = data[features], data[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=150, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=120, random_state=42),
    }
    metrics_list, trained = [], {}
    for m_name, mdl in candidates.items():
        mdl.fit(X_tr, y_tr)
        preds = mdl.predict(X_te)
        trained[m_name] = mdl
        metrics_list.append({
            "Model": m_name,
            "R2 Score": round(r2_score(y_te, preds), 4),
            "MAE": round(mean_absolute_error(y_te, preds), 2),
            "RMSE": round(np.sqrt(mean_squared_error(y_te, preds)), 2)
        })
    metrics_df = pd.DataFrame(metrics_list).sort_values(by="R2 Score", ascending=False).reset_index(drop=True)
    return trained, metrics_df, metrics_df.iloc[0]["Model"]

models, metrics_df, best_model_name = train_models(df)

# --- SIDEBAR: Portal Mode & API Key ---
with st.sidebar:
    st.title("🎓 StudyIQ AI")
    portal = st.radio("Select Portal", ["👨‍🎓 Student Portal", "👩‍🏫 Teacher / Admin Portal"])
    st.divider()
    st.subheader("🤖 AI Mentor API")
    ai_provider = st.selectbox("Provider", ["Google Gemini", "Groq (Llama 3.3)"])
    secret_key = get_secret("GEMINI_API_KEY") or get_secret("GROQ_API_KEY")
    api_key = st.text_input("Paste API Key", value=secret_key, type="password")
    st.divider()
    selected_model_name = st.selectbox("Active ML Model", metrics_df["Model"].tolist(), index=0)
    active_model = models[selected_model_name]

st.title("🎓 StudyIQ AI: Live Student Analytics & Mentorship Platform")
st.caption("OpenTDB Live Quiz API + Generative AI Mentor API + Multi-Model ML + SQLite")

# ==========================================
# PORTAL 1: STUDENT PORTAL
# ==========================================
if portal == "👨‍🎓 Student Portal":
    t1, t2, t3 = st.tabs(["📝 1. Live Diagnostic Quiz (API)", "🎯 2. AI Predictor & Study Plan", "💬 3. Live AI Doubt Chatbot"])

    with t1:
        st.subheader("Live Diagnostic Assessment (Fetched via OpenTDB REST API)")
        subj_map = {"Computer Science": 18, "Mathematics": 19, "Science & Nature": 17}
        chosen_subj = st.selectbox("Select Subject", list(subj_map.keys()))
        if st.button("🌐 Fetch Live 5-Question Quiz"):
            qs, err = fetch_live_quiz(subj_map[chosen_subj])
            if err:
                st.error(err)
            else:
                st.session_state.quiz_questions = qs
                st.session_state.quiz_score = None

        if st.session_state.quiz_questions:
            with st.form("quiz_form"):
                user_ans = []
                for idx, q in enumerate(st.session_state.quiz_questions):
                    st.write(f"**Q{idx+1}. {q['question']}**")
                    user_ans.append(st.radio("Choose answer:", q["options"], key=f"q_{idx}", label_visibility="collapsed"))
                if st.form_submit_button("✅ Submit Live Quiz"):
                    correct_cnt = sum(1 for u, q in zip(user_ans, st.session_state.quiz_questions) if u == q["correct"])
                    pct = (correct_cnt / len(st.session_state.quiz_questions)) * 100
                    st.session_state.quiz_score = pct
                    st.success(f"Live Quiz Score: **{correct_cnt}/5 ({pct:.0f}%)** — Yeh score Predictor mein use hoga!")

    with t2:
        st.subheader("AI Performance Predictor + Personalized 7-Day Study Roadmap")
        c1, c2 = st.columns(2)
        with c1:
            roll_no = st.text_input("Roll Number", "CS-301")
            name = st.text_input("Student Name", "Ankita")
            studytime = st.selectbox("Weekly Study Time", [1, 2, 3, 4], index=1,
                                     format_func=lambda x: {1: "1 (<2 hrs)", 2: "2 (2-5 hrs)", 3: "3 (5-10 hrs)", 4: "4 (>10 hrs)"}[x])
            failures = st.slider("Past Failures", 0, 3, 0)
            absences = st.slider("Absences (Days)", 0, 50, 5)
        with c2:
            freetime = st.slider("Free Time (1-5)", 1, 5, 3)
            goout = st.slider("Going Out (1-5)", 1, 5, 3)
            health = st.slider("Health Status (1-5)", 1, 5, 4)
            g1 = st.slider("1st Term Marks (G1 / 20)", 0, 20, 12)
            default_g2 = int(round(st.session_state.quiz_score / 5)) if st.session_state.quiz_score is not None else 13
            g2 = st.slider("2nd Term / Quiz Equivalent Marks (G2 / 20)", 0, 20, default_g2)

        live_q = st.session_state.quiz_score if st.session_state.quiz_score is not None else (g2 / 20 * 100)

        if st.button("🚀 Predict, Save & Generate AI Study Plan", type="primary"):
            inp = pd.DataFrame([{"studytime": studytime, "failures": failures, "absences": absences,
                                 "freetime": freetime, "goout": goout, "health": health, "G1": g1, "G2": g2}])
            pred = float(np.clip(active_model.predict(inp)[0], 0, 20))

            sim_inp = inp.copy()
            sim_inp["studytime"], sim_inp["absences"], sim_inp["goout"] = 4, min(absences, 2), min(goout, 2)
            sim_inp["G2"] = min(20, g2 + 2)
            sim_pred = float(np.clip(active_model.predict(sim_inp)[0], 0, 20))
            status = "Excellent" if pred >= 15 else ("Good (Pass)" if pred >= 10 else "At Risk (Fail)")

            save_student_record(roll_no, name, studytime, failures, absences, freetime, goout, health, g1, g2, live_q, pred, status)
            st.session_state.student_ctx = f"Student {name} ({roll_no}), G1={g1}/20, G2={g2}/20, Quiz={live_q:.0f}%, Absences={absences}, Predicted G3={pred:.1f}/20 ({status})."

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Final (G3)", f"{pred:.1f} / 20", f"{pred/20*100:.1f}%")
            m2.metric("Risk Status", status)
            m3.metric("Live Quiz Score", f"{live_q:.0f}%")
            m4.metric("What-If Potential", f"{sim_pred:.1f} / 20", f"{sim_pred - pred:+.1f}")

            st.bar_chart(pd.DataFrame({"Marks": [g1, g2, round(pred, 1), round(sim_pred, 1)]},
                                      index=["G1", "G2", "Predicted G3", "What-If Potential"]))

            with st.spinner("🤖 AI Mentor API se personalized 7-day study plan ban raha hai..."):
                prompt = (f"You are an academic mentor. Student profile: {st.session_state.student_ctx}. "
                          "Give a concise, practical 7-day study action plan and 3 improvement tips in simple bullet points.")
                st.session_state.ai_plan = call_ai_mentor(ai_provider, api_key, prompt)

        if st.session_state.ai_plan:
            st.subheader("📅 AI-Generated Personalized Study Plan")
            st.markdown(st.session_state.ai_plan)

    with t3:
        st.subheader("💬 Live AI Study Mentor (Ask Any Academic Doubt)")
        st.caption(f"Context loaded: {st.session_state.student_ctx}")
        for role, msg in st.session_state.chat_history:
            with st.chat_message(role):
                st.markdown(msg)

        with st.form("chat_form", clear_on_submit=True):
            user_q = st.text_input("Apna sawal poochein (e.g., 'How can I improve my math score in 2 weeks?'):")
            if st.form_submit_button("Send to AI Mentor") and user_q.strip():
                st.session_state.chat_history.append(("user", user_q))
                full_prompt = f"Student context: {st.session_state.student_ctx}\nStudent question: {user_q}\nReply clearly and concisely."
                reply = call_ai_mentor(ai_provider, api_key, full_prompt)
                st.session_state.chat_history.append(("assistant", reply))
                st.rerun()

# ==========================================
# PORTAL 2: TEACHER / ADMIN PORTAL
# ==========================================
else:
    a1, a2, a3, a4 = st.tabs(["🗄️ Saved Student Database", "👩‍🏫 Batch Risk Scanner", "📊 EDA Insights", "🤖 4 ML Models & XAI"])

    with a1:
        st.subheader("Stored Student Records (SQLite)")
        saved_df = load_saved_records()
        if saved_df.empty:
            st.info("Abhi koi record saved nahi hai. Student Portal mein predict karein.")
        else:
            st.dataframe(saved_df)
            c_dl, c_clr = st.columns([3, 1])
            c_dl.download_button("📥 Export CSV", saved_df.to_csv(index=False).encode("utf-8"), "saved_students.csv", "text/csv")
            if c_clr.button("🗑️ Clear Database"):
                clear_all_records()
                st.rerun()

    with a2:
        st.subheader("Whole-Class Batch Risk Scanner")
        uploaded = st.file_uploader("Upload Class CSV (Optional)", type=["csv"])
        bdf = pd.read_csv(uploaded, sep=None, engine="python") if uploaded else df.copy()
        bdf["Predicted_G3"] = np.clip(active_model.predict(bdf[features]), 0, 20).round(1)
        bdf["Risk_Status"] = np.where(bdf["Predicted_G3"] < 10, "High Risk (Fail)",
                                      np.where(bdf["Predicted_G3"] < 14, "Moderate (Pass)", "Top Performer"))
        risk_f = st.selectbox("Filter Risk", ["All", "High Risk (Fail)", "Moderate (Pass)", "Top Performer"])
        filt = bdf if risk_f == "All" else bdf[bdf["Risk_Status"] == risk_f]
        st.dataframe(filt[features + ["G3", "Predicted_G3", "Risk_Status"]].head(50))
        st.download_button("📥 Download Risk Report", filt.to_csv(index=False).encode("utf-8"), "risk_report.csv", "text/csv")

    with a3:
        st.subheader("Exploratory Data Analysis")
        e1, e2 = st.columns(2)
        e1.bar_chart(df.groupby("studytime")["G3"].mean())
        e2.bar_chart(df.groupby("failures")["G3"].mean())
        st.scatter_chart(df, x="absences", y="G3")

    with a4:
        st.subheader("Independent (X) vs Dependent (Y)")
        st.write(f"**Inputs (X):** `{', '.join(features)}` | **Target (Y):** `{target}`")
        st.dataframe(metrics_df)
        st.bar_chart(metrics_df.set_index("Model")["R2 Score"])
        imp = pd.DataFrame({"Feature": features, "Importance": models["Random Forest"].feature_importances_}).set_index("Feature")
        st.bar_chart(imp)

# --- SIDEBAR: Clickable Previous Students ---
with st.sidebar:
    st.divider()
    st.subheader("🕘 Previous Students")
    saved_sb = load_saved_records()
    if saved_sb.empty:
        st.caption("Koi student saved nahi hai.")
    else:
        for _, r in saved_sb.head(8).iterrows():
            with st.expander(f"👤 {r['roll_no']} - {r['name']} ({r['predicted_g3']}/20)"):
                st.write(f"**Quiz:** {r['quiz_score']}% | **G1/G2:** {r['g1']}/{r['g2']}")
                st.write(f"**Absences:** {r['absences']} | **Status:** {r['risk_status']}")
                st.caption(f"Saved: {r['created_at']}")
