# dashboard.py
import streamlit as st
import pandas as pd
import os
import matplotlib.pyplot as plt

LOG_FILE = 'delivery_log.csv'
SNAPSHOT_DIR = 'logs'

st.set_page_config(page_title="🏗️ Construction Material Logger", layout="wide")

# Load data safely
if os.path.exists(LOG_FILE):
    try:
        df = pd.read_csv(LOG_FILE)
        required = ['Timestamp', 'Material_Type', 'Confidence', 'Image_Path']
        if all(col in df.columns for col in required):
            df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
            df = df.dropna(subset=['Timestamp']).reset_index(drop=True)
        else:
            st.error("CSV missing required columns. Run main.py first.")
            df = pd.DataFrame(columns=required)
    except Exception as e:
        st.error(f"Error loading log: {e}")
        df = pd.DataFrame(columns=['Timestamp', 'Material_Type', 'Confidence', 'Image_Path'])
else:
    df = pd.DataFrame(columns=['Timestamp', 'Material_Type', 'Confidence', 'Image_Path'])

# Sidebar
st.sidebar.title("📋 Navigation")
page = st.sidebar.radio("Go to", ["Summary", "Detailed Log", "Settings"])

# Summary
if page == "Summary":
    st.title("📊 Delivery Summary")
    if len(df) == 0:
        st.info("No deliveries logged yet. Run main.py to start detection.")
    else:
        counts = df['Material_Type'].value_counts().reset_index()
        counts.columns = ['Material', 'Count']

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots()
            ax.bar(counts['Material'], counts['Count'], color='steelblue')
            ax.set_title('Deliveries by Material')
            st.pyplot(fig)
        with col2:
            st.metric("Total Deliveries", len(df))
            for mat in ['cement', 'steel', 'lumber']:
                val = df[df['Material_Type'] == mat].shape[0]
                st.metric(mat.capitalize(), val)

        st.subheader("🕒 Recent Deliveries")
        recent = df.sort_values('Timestamp', ascending=False).head(5)
        for _, r in recent.iterrows():
            st.write(f"**{r['Material_Type']}** at {r['Timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
            if os.path.exists(r['Image_Path']):
                st.image(r['Image_Path'], width=150)

# Detailed Log
elif page == "Detailed Log":
    st.title("📋 All Deliveries")
    if len(df) == 0:
        st.info("No deliveries logged yet.")
    else:
        st.dataframe(df.style.format({
            'Timestamp': lambda x: x.strftime('%Y-%m-%d %H:%M:%S'),
            'Confidence': '{:.1%}'
        }))
        csv_data = df.to_csv(index=False).encode('utf-8')
        st.download_button("📥 Download Log", csv_data, "delivery_log.csv", "text/csv")

# Settings
elif page == "Settings":
    st.title("⚙️ System Info")
    st.write("**Model**: yolov8n.pt (COCO, placeholder)")  
    st.write("**Confidence Threshold**: 0.6")
    st.write(f"**Log File**: `{os.path.abspath(LOG_FILE)}`")
    st.write(f"**Snapshots**: `{os.path.abspath(SNAPSHOT_DIR)}`")
    if len(df) > 0:
        last = df['Timestamp'].max().strftime('%Y-%m-%d %H:%M:%S')
        st.info(f"Last delivery: {last}")

st.markdown("---")
st.caption("GROUP 6 — Automated Construction Material Delivery Logging System (Sept 2025)")