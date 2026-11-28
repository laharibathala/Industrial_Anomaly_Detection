
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="Industrial AI Monitor",
    page_icon="🏭",
    layout="wide"
)
API_URL = "https://industrial-anomaly-detection-3g6b.onrender.com/predict"

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: linear-gradient(135deg,#100c2a,#19133d,#102d49);
    color: white;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* Main heading */
.hero {
    padding: 30px;
    border-radius: 22px;
    background: linear-gradient(120deg,#7b2ff7,#f107a3,#00c6ff);
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 10px 35px #0005;
}

.hero h1 {
    font-size: 35px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    font-size: 15px;
    margin: 0;
}

/* Cards */
.metric-card {
    background: linear-gradient(135deg,#28205b,#173d64);
    border: 1px solid #ffffff30;
    padding: 22px;
    border-radius: 18px;
    box-shadow: 0 8px 25px #0004;
    min-height: 115px;
}

.metric-card h4 {
    color: #b9c8ff;
    font-size: 14px;
    margin: 0;
}

.metric-card h2 {
    color: white;
    font-size: 30px;
    margin: 12px 0 0 0;
}

/* Input visibility and typing fix */
.stNumberInput input,
.stTextInput input,
.stTextArea textarea,
div[data-baseweb="input"] input {
    pointer-events: auto !important;
    user-select: text !important;
    cursor: text !important;
    color: #172033 !important;
    background: #ffffff !important;
    position: relative !important;
    z-index: 10 !important;
}

.stNumberInput div[data-baseweb="input"],
.stTextInput div[data-baseweb="input"] {
    background: white !important;
    pointer-events: auto !important;
}

.stNumberInput button {
    pointer-events: auto !important;
}

div[data-testid="stNumberInput"],
div[data-testid="stTextInput"] {
    pointer-events: auto !important;
    position: relative !important;
    z-index: 5 !important;
}

.stNumberInput label,
.stTextInput label {
    color: #e5e7ff !important;
    font-weight: 600 !important;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg,#7b2ff7,#f107a3) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 10px 25px !important;
    font-weight: 700 !important;
    transition: 0.3s;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    transform: translateY(-2px);
    box-shadow: 0 5px 20px #f107a366;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#17113a,#102b48);
}

section[data-testid="stSidebar"] * {
    color: white;
}

/* Headings */
h1, h2, h3 {
    color: white !important;
}

p, label {
    color: #e5e7ff;
}

/* Result */
.result-normal {
    padding: 25px;
    border-radius: 18px;
    background: linear-gradient(120deg,#087f5b,#20c997);
    color: white;
    font-size: 24px;
    font-weight: 800;
    text-align: center;
}

.result-anomaly {
    padding: 25px;
    border-radius: 18px;
    background: linear-gradient(120deg,#c92a2a,#ff6b6b);
    color: white;
    font-size: 24px;
    font-weight: 800;
    text-align: center;
}

div[data-testid="stDataFrame"] {
    background: white;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

st.sidebar.markdown("# 🏭 Industrial AI")
st.sidebar.caption("Smart Machine Monitoring System")

page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Machine Prediction", "Analytics", "About Project"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🟢 System Status")
st.sidebar.success("Application Running")
st.sidebar.markdown("### 🤖 AI Model")
st.sidebar.info("One-Class SVM")

# ---------------- HERO ----------------

st.markdown("""
<div class="hero">
    <h1>🏭 Intelligent Industrial Anomaly Detection</h1>
    <p>AI-powered predictive maintenance and real-time machine health monitoring</p>
</div>
""", unsafe_allow_html=True)

# ---------------- DATA ----------------

history_df = pd.DataFrame(st.session_state.history)

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.subheader("📊 Dashboard Overview")

    total = len(history_df)
    normal = 0
    anomalies = 0

    if total > 0:
        normal = int((history_df["Status"] == "Normal").sum())
        anomalies = int((history_df["Status"] == "Anomaly").sum())

    rate = round(normal / total * 100, 1) if total else 0

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f'<div class="metric-card"><h4>📈 Total Predictions</h4><h2>{total}</h2></div>', unsafe_allow_html=True)

    with c2:
        st.markdown(f'<div class="metric-card"><h4>✅ Normal Machines</h4><h2>{normal}</h2></div>', unsafe_allow_html=True)

    with c3:
        st.markdown(f'<div class="metric-card"><h4>🚨 Anomalies</h4><h2>{anomalies}</h2></div>', unsafe_allow_html=True)

    with c4:
        st.markdown(f'<div class="metric-card"><h4>💚 Normal Rate</h4><h2>{rate}%</h2></div>', unsafe_allow_html=True)

    st.markdown("### 📡 Machine Monitoring")

    if total > 0:
        col1, col2 = st.columns(2)

        with col1:
            counts = history_df["Status"].value_counts().reset_index()
            counts.columns = ["Status", "Count"]

            fig = px.pie(
                counts,
                names="Status",
                values="Count",
                hole=0.6,
                title="Machine Health Distribution",
                color="Status",
                color_discrete_map={
                    "Normal": "#20c997",
                    "Anomaly": "#ff4d6d"
                }
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=rate,
                title={"text": "Normal Machine Rate"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#20c997"},
                    "steps": [
                        {"range": [0, 50], "color": "#522"},
                        {"range": [50, 100], "color": "#174d49"}
                    ]
                }
            ))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### 🕒 Recent Predictions")
        st.dataframe(history_df.tail(10), use_container_width=True)

    else:
        st.info("No predictions yet. Open Machine Prediction to start monitoring.")

# ---------------- MACHINE PREDICTION ----------------

elif page == "Machine Prediction":

    st.subheader("⚙️ Machine Sensor Input")
    st.write("Enter the sensor readings below and click Predict.")

    st.markdown("### 🌡️ Temperature Sensors")

    # Inputs deliberately outside st.form so they remain directly editable.
    col1, col2 = st.columns(2)

    with col1:
        air_temp = st.number_input(
            "Air Temperature (K)",
            min_value=250.0,
            max_value=350.0,
            value=298.1,
            step=0.1,
            key="air_temp"
        )

    with col2:
        process_temp = st.number_input(
            "Process Temperature (K)",
            min_value=250.0,
            max_value=400.0,
            value=308.6,
            step=0.1,
            key="process_temp"
        )

    st.markdown("### ⚙️ Mechanical Sensors")

    col3, col4, col5 = st.columns(3)

    with col3:
        rpm = st.number_input(
            "Rotational Speed (rpm)",
            min_value=0,
            max_value=5000,
            value=1500,
            step=10,
            key="rpm"
        )

    with col4:
        torque = st.number_input(
            "Torque (Nm)",
            min_value=0.0,
            max_value=150.0,
            value=40.0,
            step=0.5,
            key="torque"
        )

    with col5:
        tool_wear = st.number_input(
            "Tool Wear (min)",
            min_value=0,
            max_value=300,
            value=100,
            step=1,
            key="tool_wear"
        )

    st.markdown("---")

    if st.button("🔍 ANALYZE MACHINE", use_container_width=True):

        payload = {
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rpm,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear
        }

        try:
            with st.spinner("🤖 AI model is analyzing sensor readings..."):

                response = requests.post(
                    API_URL,
                    json=payload,
                    timeout=15
                )

            if response.status_code == 200:

                result = response.json()
                status = result["status"]
                prediction = result["prediction"]

                st.session_state.history.append({
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Air Temperature": air_temp,
                    "Process Temperature": process_temp,
                    "Rotational Speed": rpm,
                    "Torque": torque,
                    "Tool Wear": tool_wear,
                    "Prediction": prediction,
                    "Status": status
                })

                if status == "Normal":
                    st.markdown(
                        f'<div class="result-normal">✅ {prediction}</div>',
                        unsafe_allow_html=True
                    )
                    st.success("Machine is operating within the model's normal pattern.")

                else:
                    st.markdown(
                        f'<div class="result-anomaly">🚨 {prediction}</div>',
                        unsafe_allow_html=True
                    )
                    st.warning("Unusual sensor pattern detected. Inspect the machine.")

            else:
                st.error(f"API Error: {response.text}")

        except requests.exceptions.ConnectionError:
            st.error("Unable to connect to the deployed backend. Please check the API URL or Render service status.")

        except requests.exceptions.RequestException as e:
            st.error(f"Request failed: {e}")

    st.caption("Note: Predictions are based on the trained One-Class SVM model.")

# ---------------- ANALYTICS ----------------

elif page == "Analytics":

    st.subheader("📈 Machine Analytics")

    if not history_df.empty:

        selected_sensor = st.selectbox(
            "Select Sensor",
            ["Air Temperature", "Process Temperature", "Rotational Speed", "Torque", "Tool Wear"]
        )

        fig = px.line(
            history_df,
            x="Time",
            y=selected_sensor,
            markers=True,
            title=f"{selected_sensor} Trend",
            template="plotly_dark"
        )

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### 📋 Complete Prediction Records")
        st.dataframe(history_df, use_container_width=True)

        if st.button("🗑️ Clear Prediction History"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("Analytics will appear after your first prediction.")

# ---------------- ABOUT ----------------

elif page == "About Project":

    st.subheader("💡 About This Project")

    st.markdown("""
    This project uses Machine Learning to identify unusual patterns
    in industrial machine sensor readings.

    ### 🧠 Technologies Used
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Isolation Forest
    - One-Class SVM
    - FastAPI
    - Streamlit
    - Plotly

    ### 🎯 Project Objectives
    - Monitor industrial sensor readings
    - Detect unusual machine behaviour
    - Support predictive maintenance
    - Reduce unexpected machine downtime

    ### 🔬 Selected Model
    One-Class SVM
    """)

# ---------------- FOOTER ----------------

st.markdown("---")
st.markdown(
    "<center>✨ Intelligent Industrial Anomaly Detection System | Powered by Machine Learning ✨</center>",
    unsafe_allow_html=True
)
