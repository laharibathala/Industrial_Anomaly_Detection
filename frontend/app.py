
import streamlit as st
import requests
import pandas as pd

st.set_page_config(
    page_title="Industrial Anomaly Detection",
    page_icon="🏭",
    layout="wide"
)

# Initialize prediction history
if "history" not in st.session_state:
    st.session_state.history = []

# Dashboard title
st.title("🏭 Intelligent Industrial Anomaly Detection")
st.write("Machine Health Monitoring Dashboard")
st.divider()

# Sidebar
st.sidebar.title("⚙️ Project Information")
st.sidebar.write("**Project:** Industrial Anomaly Detection")
st.sidebar.write("**Models:** One-Class SVM, Isolation Forest")
st.sidebar.write("**Backend:** FastAPI")
st.sidebar.write("**Frontend:** Streamlit")

# Sensor inputs
st.subheader("📊 Machine Sensor Readings")

col1, col2 = st.columns(2)

with col1:
    air_temp = st.number_input(
        "Air Temperature (K)", 250.0, 350.0, 298.1
    )
    process_temp = st.number_input(
        "Process Temperature (K)", 250.0, 400.0, 308.6
    )
    rotational_speed = st.number_input(
        "Rotational Speed (rpm)", 0, 10000, 1500
    )

with col2:
    torque = st.number_input(
        "Torque (Nm)", 0.0, 200.0, 40.0
    )
    tool_wear = st.number_input(
        "Tool Wear (min)", 0, 500, 100
    )

# KPI cards
st.divider()
st.subheader("📈 Current Sensor Overview")

k1, k2, k3, k4, k5 = st.columns(5)

k1.metric("Air Temp", f"{air_temp} K")
k2.metric("Process Temp", f"{process_temp} K")
k3.metric("Speed", f"{rotational_speed} rpm")
k4.metric("Torque", f"{torque} Nm")
k5.metric("Tool Wear", f"{tool_wear} min")

# Prediction
st.divider()

if st.button("🔍 Detect Machine Anomaly", use_container_width=True):

    sensor_data = {
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=sensor_data,
            timeout=10
        )

        if response.status_code == 200:
            result = response.json()

            if "status" in result:
                status = result["status"]

                st.session_state.history.append({
                    "Reading": len(st.session_state.history) + 1,
                    "Air Temperature": air_temp,
                    "Process Temperature": process_temp,
                    "Rotational Speed": rotational_speed,
                    "Torque": torque,
                    "Tool Wear": tool_wear,
                    "Status": status
                })

                if status == "Normal":
                    st.success("✅ Normal Machine")
                elif status == "Anomaly":
                    st.error("⚠️ Anomaly Detected")
            else:
                st.error(result.get("error", "Unexpected API response"))

        else:
            st.error(f"API Error: {response.status_code}")

    except requests.exceptions.RequestException as error:
        st.error(f"Backend connection error: {error}")

# Prediction history
st.divider()
st.subheader("📋 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    total = len(history_df)
    normal = (history_df["Status"] == "Normal").sum()
    anomalies = (history_df["Status"] == "Anomaly").sum()

    a, b, c = st.columns(3)
    a.metric("Total Predictions", total)
    b.metric("Normal Predictions", normal)
    c.metric("Anomalies Detected", anomalies)

    st.dataframe(history_df, use_container_width=True)

    st.subheader("📊 Sensor Reading Charts")

    chart_data = history_df.set_index("Reading")[
        ["Torque", "Tool Wear"]
    ]

    st.line_chart(chart_data)

    if st.button("Clear Prediction History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No prediction history yet. Run a machine prediction to get started.")

st.divider()
st.caption("Developed using Python | Scikit-learn | FastAPI | Streamlit")
