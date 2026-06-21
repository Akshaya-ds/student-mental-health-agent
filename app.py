"""
Student Mental Health Assessment Agent
A Streamlit application that predicts mental health risk using a trained
Logistic Regression model and generates personalized advice using Gemini AI.
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import google.generativeai as genai

# ----------------------------------------------------------------------------
# PAGE CONFIGURATION
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Mental Health Assessment Agent",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------------------------
# CUSTOM CSS - MODERN PROFESSIONAL UI
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Hide default Streamlit chrome for a cleaner premium feel */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}

    .stApp {
        background: radial-gradient(circle at 10% 0%, #1b1f3b 0%, #0b0e1a 45%, #06070f 100%);
    }

    /* ---------------- HERO SECTION ---------------- */
    .hero-wrap {
        position: relative;
        padding: 3rem 2rem 2.5rem 2rem;
        border-radius: 24px;
        margin-bottom: 2rem;
        background: linear-gradient(135deg, rgba(79,70,229,0.25), rgba(6,182,212,0.18));
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 20px 60px rgba(79,70,229,0.18);
        overflow: hidden;
        text-align: center;
    }
    .hero-wrap::before {
        content: "";
        position: absolute;
        top: -60px; right: -60px;
        width: 220px; height: 220px;
        background: radial-gradient(circle, rgba(6,182,212,0.35), transparent 70%);
        border-radius: 50%;
    }
    .hero-wrap::after {
        content: "";
        position: absolute;
        bottom: -80px; left: -40px;
        width: 260px; height: 260px;
        background: radial-gradient(circle, rgba(79,70,229,0.35), transparent 70%);
        border-radius: 50%;
    }
    .hero-badge {
        display: inline-block;
        padding: 0.35rem 1rem;
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.15);
        border-radius: 999px;
        font-size: 0.78rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #A5B4FC;
        font-weight: 600;
        margin-bottom: 1rem;
        position: relative;
        z-index: 1;
    }
    .main-header {
        font-family: 'Poppins', sans-serif;
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #818CF8, #67E8F9, #818CF8);
        background-size: 200% auto;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.4rem;
        position: relative;
        z-index: 1;
        animation: shine 6s linear infinite;
    }
    @keyframes shine {
        to { background-position: 200% center; }
    }
    .sub-header {
        text-align: center;
        color: #9CA3AF;
        font-size: 1.08rem;
        max-width: 640px;
        margin: 0 auto;
        position: relative;
        z-index: 1;
        line-height: 1.6;
    }

    /* ---------------- FADE-IN ANIMATION ---------------- */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(14px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .hero-wrap, .card, div[data-testid="stVerticalBlockBorderWrapper"] {
        animation: fadeInUp 0.5s ease both;
    }

    /* ---------------- GENERIC CARD ---------------- */
    .card {
        background: rgba(255,255,255,0.04);
        backdrop-filter: blur(12px);
        padding: 1.8rem;
        border-radius: 20px;
        box-shadow: 0 8px 30px rgba(0,0,0,0.25);
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255,255,255,0.08);
        transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
    }
    .card:hover {
        transform: translateY(-3px);
        box-shadow: 0 16px 44px rgba(79,70,229,0.22);
        border-color: rgba(129,140,248,0.35);
    }
    .card h3 {
        font-family: 'Poppins', sans-serif;
        color: #E0E7FF !important;
        font-size: 1.3rem;
        margin-top: 0;
    }
    .card p, .card li {
        color: #C7CCDB !important;
        line-height: 1.7;
        font-size: 0.97rem;
    }
    .card b, .card strong { color: #A5B4FC !important; }
    .card code {
        background: rgba(99,102,241,0.18);
        color: #C4B5FD;
        padding: 0.15rem 0.4rem;
        border-radius: 6px;
    }

    .section-label {
        font-family: 'Poppins', sans-serif;
        font-weight: 700;
        font-size: 1.15rem;
        color: #E5E7EB;
        margin: 0.4rem 0 1rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* ---------------- RISK BADGES ---------------- */
    .risk-low, .risk-moderate, .risk-high {
        padding: 1.4rem;
        border-radius: 16px;
        text-align: center;
        font-family: 'Poppins', sans-serif;
        font-size: 1.5rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        margin: 0.5rem 0 1.5rem 0;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3);
        border: 1px solid rgba(255,255,255,0.12);
    }
    .risk-low { background: linear-gradient(135deg, #059669, #34D399); color: white; }
    .risk-moderate { background: linear-gradient(135deg, #D97706, #FBBF24); color: white; }
    .risk-high { background: linear-gradient(135deg, #DC2626, #F87171); color: white; }

    /* ---------------- METRIC BOX ---------------- */
    .metric-box {
        background: rgba(255,255,255,0.04);
        border-radius: 16px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
        backdrop-filter: blur(10px);
    }
    .metric-box [data-testid="stMetricValue"] {
        color: #A5B4FC;
        font-family: 'Poppins', sans-serif;
    }
    .metric-box [data-testid="stMetricLabel"] {
        color: #9CA3AF;
    }

    /* ---------------- AI ADVICE BOX ---------------- */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(135deg, rgba(79,70,229,0.12), rgba(6,182,212,0.08)) !important;
        border-radius: 16px !important;
        border: 1px solid rgba(129,140,248,0.3) !important;
        padding: 0.6rem !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] p,
    div[data-testid="stVerticalBlockBorderWrapper"] li,
    div[data-testid="stVerticalBlockBorderWrapper"] h1,
    div[data-testid="stVerticalBlockBorderWrapper"] h2,
    div[data-testid="stVerticalBlockBorderWrapper"] h3,
    div[data-testid="stVerticalBlockBorderWrapper"] h4,
    div[data-testid="stVerticalBlockBorderWrapper"] strong,
    div[data-testid="stVerticalBlockBorderWrapper"] span {
        color: #E5E7EB !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] h3 {
        font-family: 'Poppins', sans-serif;
        color: #A5B4FC !important;
    }

    /* ---------------- INPUTS ---------------- */
    div[data-testid="stSelectbox"] label, div[data-testid="stNumberInput"] label {
        color: #C7CCDB !important;
        font-weight: 600;
        font-size: 0.92rem;
    }
    div[data-baseweb="select"] > div, input[type="number"] {
        background-color: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        border-radius: 10px !important;
        color: #F3F4F6 !important;
    }

    /* ---------------- BUTTONS ---------------- */
    div[data-testid="stButton"] button, div[data-testid="stDownloadButton"] button {
        background: linear-gradient(135deg, #4F46E5, #06B6D4);
        color: white;
        font-weight: 700;
        font-family: 'Poppins', sans-serif;
        border: none;
        border-radius: 12px;
        padding: 0.7rem 1.2rem;
        box-shadow: 0 8px 24px rgba(79,70,229,0.35);
        transition: all 0.25s ease;
    }
    div[data-testid="stButton"] button:hover, div[data-testid="stDownloadButton"] button:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 30px rgba(6,182,212,0.45);
    }

    /* ---------------- DIVIDER ---------------- */
    hr {
        border-color: rgba(255,255,255,0.08) !important;
    }

    /* ---------------- SIDEBAR ---------------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F1226, #06070F);
        border-right: 1px solid rgba(255,255,255,0.06);
    }
    section[data-testid="stSidebar"] * {
        color: #E5E7EB !important;
    }
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
        font-family: 'Poppins', sans-serif;
        background: linear-gradient(90deg, #818CF8, #67E8F9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        background: rgba(255,255,255,0.03);
        border-radius: 10px;
        padding: 0.5rem 0.8rem;
        margin-bottom: 0.4rem;
        border: 1px solid rgba(255,255,255,0.06);
        transition: all 0.2s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
        background: rgba(99,102,241,0.15);
        border-color: rgba(129,140,248,0.4);
    }

    /* ---------------- DATAFRAME ---------------- */
    div[data-testid="stDataFrame"] {
        border-radius: 14px;
        overflow: hidden;
        border: 1px solid rgba(255,255,255,0.08);
    }

    /* ---------------- ABOUT GRID ---------------- */
    .about-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 1.2rem;
    }
    @media (max-width: 768px) {
        .about-grid { grid-template-columns: 1fr; }
    }
    .icon-circle {
        width: 46px; height: 46px;
        border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        background: linear-gradient(135deg, #4F46E5, #06B6D4);
        font-size: 1.3rem;
        margin-bottom: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# CONSTANTS
# ----------------------------------------------------------------------------
HISTORY_FILE = "student_history.csv"

COURSE_OPTIONS = [
    'ala', 'banking studies', 'bcs', 'benl', 'biomedical science', 'biotechnology',
    'bit', 'business administration', 'communication', 'cts', 'diploma nursing',
    'diploma tesl', 'econs', 'engin', 'engine', 'engineering', 'enm', 'fiqh',
    'fiqh fatwa', 'human resources', 'human sciences', 'irkhs', 'islamic education',
    'it', 'kenms', 'kirkhs', 'koe', 'kop', 'law', 'laws', 'malcom', 'marine science',
    'mathemathics', 'mhsc', 'nursing', 'pendidikan islam', 'psychology',
    'radiography', 'taasl', 'usuluddin'
]

YEAR_OPTIONS = ['year 1', 'year 2', 'year 3', 'year 4']

CGPA_OPTIONS = ['below 2.00', '2.00 - 2.49', '2.50 - 2.99', '3.00 - 3.49', '3.50 - 4.00']

# ----------------------------------------------------------------------------
# LOAD MODEL, SCALER, FEATURE NAMES
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    """Load the trained model, scaler, and feature names from disk."""
    try:
        with open("model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("scaler.pkl", "rb") as f:
            scaler = pickle.load(f)
        with open("feature_names.pkl", "rb") as f:
            feature_names = pickle.load(f)
        return model, scaler, feature_names
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        return None, None, None

model, scaler, feature_names = load_artifacts()

# ----------------------------------------------------------------------------
# GEMINI AI CONFIGURATION
# ----------------------------------------------------------------------------
def configure_gemini(api_key):
    """Configure the Gemini AI client with the provided API key."""
    try:
        genai.configure(api_key=api_key)
        return True
    except Exception as e:
        st.error(f"Error configuring Gemini API: {e}")
        return False


def generate_gemini_advice(api_key, age, gender, course, year, cgpa, risk_level):
    """Generate personalized mental health advice using Gemini 2.5 Flash."""
    try:
        configure_gemini(api_key)
        gemini_model = genai.GenerativeModel("gemini-2.5-flash")

        prompt = f"""
        You are a warm, friendly mental health buddy for a college student.
        Student profile:
        - Age: {age}, Gender: {gender}
        - Course: {course}, Year: {year}, CGPA: {cgpa}
        - Risk Level: {risk_level}

        Write a medium-length response in plain, simple, everyday English (no jargon).
        Not too short, not too long — easy to read in under a minute. Use this format:

        **How you're doing:** 2-3 warm, encouraging sentences about their situation.

        **A few things that might help:**
        - tip 1 (1-2 lines, specific and actionable)
        - tip 2 (1-2 lines, specific and actionable)
        - tip 3 (1-2 lines, specific and actionable)
        - tip 4 (1-2 lines, specific and actionable)

        **One last thing:** 2 short sentences — gentle encouragement, and if risk is Moderate or High, a kind nudge to talk to a counselor or someone they trust.

        Keep the total response around 150-180 words. Friendly tone, short sentences, no long paragraphs.
        """

        response = gemini_model.generate_content(prompt)
        return response.text

    except Exception as e:
        return (
            "⚠️ Unable to generate AI-powered advice at this time.\n\n"
            f"Error details: {str(e)}\n\n"
            "Please check your Gemini API key and internet connection, "
            "or try again later. In the meantime, consider reaching out to "
            "your campus counseling center if you are feeling overwhelmed."
        )

# ----------------------------------------------------------------------------
# FEATURE VECTOR CONSTRUCTION
# ----------------------------------------------------------------------------
def build_feature_vector(age, gender, course, year, cgpa, marital_status, feature_names):
    """Convert raw user inputs into a correctly ordered one-hot feature vector."""
    # Initialize all features to 0
    input_data = {feature: 0 for feature in feature_names}

    # Numeric feature
    if "age" in input_data:
        input_data["age"] = age

    # Gender (binary encoding: gender_male)
    if gender == "Male" and "gender_male" in input_data:
        input_data["gender_male"] = 1

    # Course one-hot
    course_col = f"course_{course.lower()}"
    if course_col in input_data:
        input_data[course_col] = 1

    # Year one-hot (year 1 is baseline/dropped column)
    year_col = f"year_{year.lower()}"
    if year_col in input_data:
        input_data[year_col] = 1

    # CGPA one-hot (below 2.00 is baseline/dropped column)
    cgpa_col = f"cgpa_{cgpa.lower()}"
    if cgpa_col in input_data:
        input_data[cgpa_col] = 1

    # Marital status binary
    if marital_status == "Married" and "marital_status_1" in input_data:
        input_data["marital_status_1"] = 1

    # Build dataframe in correct column order
    feature_df = pd.DataFrame([input_data])[feature_names]
    return feature_df

# ----------------------------------------------------------------------------
# RISK CATEGORY HELPER
# ----------------------------------------------------------------------------
def get_risk_category(risk_score):
    """Convert a numeric risk score (0-1) into a category label."""
    if risk_score < 0.34:
        return "Low Risk", "risk-low"
    elif risk_score < 0.67:
        return "Moderate Risk", "risk-moderate"
    else:
        return "High Risk", "risk-high"

# ----------------------------------------------------------------------------
# HISTORY MANAGEMENT
# ----------------------------------------------------------------------------
def save_to_history(record):
    """Append an assessment record to the CSV history file."""
    df_record = pd.DataFrame([record])
    if os.path.exists(HISTORY_FILE):
        df_record.to_csv(HISTORY_FILE, mode="a", header=False, index=False)
    else:
        df_record.to_csv(HISTORY_FILE, mode="w", header=True, index=False)


def load_history():
    """Load the assessment history from the CSV file.
    Handles missing file, empty file, and corrupt/unreadable file cases
    gracefully instead of crashing the app.
    """
    empty_df = pd.DataFrame(columns=[
        "Timestamp", "Age", "Gender", "Course", "Year", "CGPA",
        "Marital_Status", "Risk_Score", "Risk_Category"
    ])

    if not os.path.exists(HISTORY_FILE):
        return empty_df

    # If the file exists but has zero bytes, reading it raises EmptyDataError
    if os.path.getsize(HISTORY_FILE) == 0:
        return empty_df

    try:
        df = pd.read_csv(HISTORY_FILE)
        if df.empty:
            return empty_df
        return df
    except pd.errors.EmptyDataError:
        return empty_df
    except Exception as e:
        st.warning(f"Could not read history file, it may be corrupted: {e}")
        return empty_df

# ----------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------------------------------------------------
st.sidebar.markdown('<h2 style="margin-bottom:0.2rem;">🧠 Navigation</h2>', unsafe_allow_html=True)
page = st.sidebar.radio("Go to", ["Assessment", "History", "About"], label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.info("This tool provides a preliminary screening only and is not a substitute for professional diagnosis.")

# ----------------------------------------------------------------------------
# GEMINI API KEY (centralized — loaded from Streamlit secrets, not user input)
# ----------------------------------------------------------------------------
# Users do NOT need their own Gemini API key. The key is configured once by
# the app owner via .streamlit/secrets.toml (local) or the Streamlit Cloud
# "Secrets" settings panel (deployed). This way every visitor can use the
# AI advice feature without knowing anything about Gemini/API keys.
try:
    gemini_api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    gemini_api_key = None
    st.sidebar.warning("⚠️ Gemini API key not configured by the app owner. AI advice will be unavailable.")

# ----------------------------------------------------------------------------
# PAGE: ASSESSMENT
# ----------------------------------------------------------------------------
if page == "Assessment":
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-badge">🧠 AI-Powered Screening</div>
        <div class="main-header">Student Mental Health Assessment</div>
        <div class="sub-header">A confidential, intelligent screening tool that blends machine learning with
        Gemini AI to understand your wellbeing and offer personalized, supportive guidance — in seconds.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">📋 Tell us about yourself</div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            age = st.number_input("Age", min_value=15, max_value=40, value=20, step=1)
            course = st.selectbox("Course", sorted(COURSE_OPTIONS))

        with col2:
            year = st.selectbox("Year of Study", YEAR_OPTIONS)
            cgpa = st.selectbox("CGPA", CGPA_OPTIONS)
            marital_status = st.selectbox("Marital Status", ["Single", "Married"])

        st.markdown('</div>', unsafe_allow_html=True)

        submit = st.button("🔍 Run Assessment", use_container_width=True)

    if submit:
        if model is None or scaler is None or feature_names is None:
            st.error("Model artifacts not loaded. Please check model.pkl, scaler.pkl, and feature_names.pkl.")
        else:
            try:
                # Build feature vector
                feature_df = build_feature_vector(age, gender, course, year, cgpa, marital_status, feature_names)

                # Scale features
                scaled_features = scaler.transform(feature_df)

                # Predict probability of risk (assumes class 1 = at-risk)
                risk_score = model.predict_proba(scaled_features)[0][1]
                risk_label, risk_css_class = get_risk_category(risk_score)

                st.markdown("---")
                st.markdown('<div class="section-label">📊 Assessment Results</div>', unsafe_allow_html=True)

                res_col1, res_col2 = st.columns([1, 2])
                with res_col1:
                    st.metric("Risk Score", f"{risk_score * 100:.1f}%")
                with res_col2:
                    st.progress(min(max(risk_score, 0.0), 1.0))

                st.markdown(f'<div class="{risk_css_class}">{risk_label}</div>', unsafe_allow_html=True)

                # Save to history
                record = {
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Age": age,
                    "Gender": gender,
                    "Course": course,
                    "Year": year,
                    "CGPA": cgpa,
                    "Marital_Status": marital_status,
                    "Risk_Score": round(risk_score * 100, 2),
                    "Risk_Category": risk_label
                }
                save_to_history(record)

                # Gemini AI advice
                st.markdown('<div class="section-label">💡 Personalized AI Guidance</div>', unsafe_allow_html=True)
                if gemini_api_key:
                    with st.spinner("Generating personalized advice with Gemini AI..."):
                        advice = generate_gemini_advice(
                            gemini_api_key, age, gender, course, year, cgpa, risk_label
                        )
                    # Render inside a styled bordered container so Gemini's
                    # markdown (headings, bullet points, bold text) displays
                    # correctly instead of being flattened by raw HTML.
                    with st.container(border=True):
                        st.markdown(advice)
                else:
                    advice = "AI-generated advice is currently unavailable because the app owner has not configured a Gemini API key. Your risk score above is still valid."
                    st.warning(advice)

                # Download report
                report_text = f"""
STUDENT MENTAL HEALTH ASSESSMENT REPORT
========================================
Date: {record['Timestamp']}

Student Profile:
- Age: {age}
- Gender: {gender}
- Course: {course}
- Year of Study: {year}
- CGPA: {cgpa}
- Marital Status: {marital_status}

Assessment Result:
- Risk Score: {risk_score * 100:.1f}%
- Risk Category: {risk_label}

Personalized Advice:
{advice}

----------------------------------------
Disclaimer: This is a preliminary AI-based screening tool and not a
substitute for professional medical or psychological diagnosis.
"""
                st.download_button(
                    label="📥 Download Report",
                    data=report_text,
                    file_name=f"mental_health_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )

            except Exception as e:
                st.error(f"An error occurred during assessment: {e}")

# ----------------------------------------------------------------------------
# PAGE: HISTORY
# ----------------------------------------------------------------------------
elif page == "History":
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-badge">📈 Tracking & Insights</div>
        <div class="main-header">Assessment History</div>
        <div class="sub-header">Review past assessments, monitor trends, and keep track of risk patterns over time.</div>
    </div>
    """, unsafe_allow_html=True)

    history_df = load_history()

    if history_df.empty or "Risk_Score" not in history_df.columns:
        st.info("No assessment history found yet. Complete an assessment to see results here.")
    else:
        total_assessments = len(history_df)
        avg_risk = history_df["Risk_Score"].mean()
        high_risk_cases = len(history_df[history_df["Risk_Category"] == "High Risk"])

        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("Total Assessments", total_assessments)
            st.markdown('</div>', unsafe_allow_html=True)
        with m2:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("Average Risk", f"{avg_risk:.1f}%")
            st.markdown('</div>', unsafe_allow_html=True)
        with m3:
            st.markdown('<div class="metric-box">', unsafe_allow_html=True)
            st.metric("High Risk Cases", high_risk_cases)
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown('<div class="section-label">📑 Full History</div>', unsafe_allow_html=True)
        st.dataframe(history_df, use_container_width=True)

        # Clear history option
        if st.button("🗑️ Clear History"):
            if os.path.exists(HISTORY_FILE):
                os.remove(HISTORY_FILE)
                st.success("History cleared. Please refresh the page.")

# ----------------------------------------------------------------------------
# PAGE: ABOUT
# ----------------------------------------------------------------------------
elif page == "About":
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-badge">ℹ️ The Project</div>
        <div class="main-header">About This Project</div>
        <div class="sub-header">An AI-powered companion built to look out for student wellbeing — combining
        machine learning with generative AI for thoughtful, personalized support.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <div class="icon-circle">🎯</div>
        <h3>Project Purpose</h3>
        <p>
        The Student Mental Health Assessment Agent is an AI-powered screening tool designed
        to help identify students who may be at risk of mental health challenges such as
        stress, anxiety, or depression. It combines a trained machine learning model with
        generative AI to provide both a quantitative risk score and personalized, empathetic
        guidance.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="about-grid">
        <div class="card">
            <div class="icon-circle">⚙️</div>
            <h3>How It Works</h3>
            <ol>
                <li>The student fills in basic demographic and academic information.</li>
                <li>Inputs are converted into a feature vector matching the model's training data.</li>
                <li>Features are scaled using a pre-trained <code>StandardScaler</code>.</li>
                <li>A <b>Logistic Regression</b> model predicts the probability of mental health risk.</li>
                <li>The result is categorized into <b>Low</b>, <b>Moderate</b>, or <b>High</b> risk.</li>
                <li><b>Gemini 2.5 Flash</b> generates personalized, supportive advice based on the profile and risk level.</li>
                <li>The assessment is logged to a history file for tracking trends over time.</li>
            </ol>
        </div>
        <div class="card">
            <div class="icon-circle">🧰</div>
            <h3>Technology Stack</h3>
            <ul>
                <li><b>Frontend:</b> Streamlit</li>
                <li><b>Machine Learning:</b> Scikit-learn (Logistic Regression)</li>
                <li><b>Generative AI:</b> Google Gemini 2.5 Flash</li>
                <li><b>Data Handling:</b> Pandas, NumPy</li>
                <li><b>Styling:</b> Custom CSS, glassmorphism UI</li>
            </ul>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <div class="icon-circle">⚠️</div>
        <h3>Disclaimer</h3>
        <p>
        This tool is intended for <b>educational and preliminary screening purposes only</b>.
        It is <b>not</b> a diagnostic tool and should not replace professional medical or
        psychological consultation. If you or someone you know is struggling, please reach
        out to a licensed mental health professional or campus counseling services.
        </p>
    </div>
    """, unsafe_allow_html=True)