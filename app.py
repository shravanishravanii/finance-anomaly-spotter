import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from fpdf import FPDF
import google.generativeai as genai
import os
from model import AnomalyDetector

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="💰 Personal Finance Anomaly Spotter",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("💰 Personal Finance Anomaly Spotter")
st.caption("Upload your bank statement CSV and instantly detect unusual spending — powered by ML + Gemini AI.")

# ─── Gemini Setup ────────────────────────────────────────────────────────────
try:
    genai.configure(api_key=st.secrets["GEMINI_API_KEY"], transport="rest")
    gemini = genai.GenerativeModel("gemini-1.5-flash-8b")
    gemini_available = True
except Exception:
    gemini_available = False

def ask_gemini(prompt):
    if not gemini_available:
        return "AI summary unavailable — Gemini API not configured."
    try:
        response = gemini.generate_content(prompt)
        return response.text
    except Exception as e:
        return "AI summary temporarily unavailable due to API quota limits. Core anomaly detection is fully functional."

# ─── SQLite Chat History ─────────────────────────────────────────────────────
conn = sqlite3.connect("chat_history.db", check_same_thread=False)
cursor = conn.cursor()
cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user TEXT,
        bot TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
""")
conn.commit()

def save_chat(user_msg, bot_msg):
    cursor.execute("INSERT INTO chat (user, bot) VALUES (?, ?)", (user_msg, bot_msg))
    conn.commit()

def fetch_chat():
    cursor.execute("SELECT user, bot, timestamp FROM chat ORDER BY timestamp DESC")
    return cursor.fetchall()

def clear_chat():
    cursor.execute("DELETE FROM chat")
    conn.commit()

# ─── PDF Report Generator ────────────────────────────────────────────────────
class FinanceReport(FPDF):
    def header(self):
        self.set_font("Arial", "B", 16)
        self.cell(0, 10, "Personal Finance Anomaly Report", ln=True, align="C")
        self.ln(5)

    def section_title(self, title):
        self.set_font("Arial", "B", 13)
        self.set_fill_color(230, 240, 255)
        self.cell(0, 9, title, ln=True, fill=True)
        self.ln(3)

    def section_body(self, text):
        self.set_font("Arial", "", 11)
        self.multi_cell(0, 8, text.encode('latin-1', 'replace').decode('latin-1'))
        self.ln(3)

def generate_pdf(df, anomalies, summary_text):
    pdf = FinanceReport()
    pdf.add_page()

    pdf.section_title("Report Overview")
    pdf.section_body(
        f"Total transactions analysed: {len(df)}\n"
        f"Anomalies detected: {len(anomalies)}\n"
        f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}"
    )

    pdf.section_title("AI-Generated Summary")
    pdf.section_body(summary_text)

    pdf.section_title("Flagged Transactions")
    for _, row in anomalies.iterrows():
        line = (
            f"Date: {str(row['Date'])[:10]} | "
            f"Amount: ₹{row['Amount']:.2f} | "
            f"Category: {row['Category']} | "
            f"Description: {row['Description']} | "
            f"Anomaly Score: {row['Anomaly_Score']:.4f}"
        )
        pdf.section_body(line)

    path = "finance_anomaly_report.pdf"
    pdf.output(path, "F")
    return path

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    contamination = st.slider(
        "Sensitivity (% flagged as anomalies)",
        min_value=1, max_value=20, value=5, step=1
    )
    st.caption("Higher = more transactions flagged")

    st.divider()
    st.header("📂 Use Sample Data")
    use_sample = st.button("Load Sample Dataset")

    st.divider()
    if st.button("🗑️ Clear Chat History"):
        clear_chat()
        st.success("Chat history cleared.")

    history = fetch_chat()
    if history:
        if st.button("⬇️ Download Chat History"):
            history_str = "\n".join(
                [f"[{ts}] You: {u}\nBot: {b}" for u, b, ts in history]
            )
            st.download_button("Download", history_str, file_name="chat_history.txt")

# ─── File Upload ──────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload your bank statement (CSV)",
    type=["csv"],
    help="Needs columns: Date, Amount, Category, Description"
)

# Load data
df_raw = None

if use_sample:
    if os.path.exists("data/transactions.csv"):
        st.session_state['df_raw'] = pd.read_csv("data/transactions.csv")
        st.success("Sample dataset loaded.")
    else:
        st.warning("Sample data not found. Run python generate_data.py first.")

elif uploaded_file:
    st.session_state['df_raw'] = pd.read_csv(uploaded_file)
    st.success(f"Uploaded: {uploaded_file.name}")

df_raw = st.session_state.get('df_raw', None)

# ─── Main Analysis ────────────────────────────────────────────────────────────
if df_raw is not None:

    # Preview
    st.subheader("📋 Dataset Preview")
    st.dataframe(df_raw.head(10), use_container_width=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", len(df_raw))
    col2.metric("Total Spent", f"₹{pd.to_numeric(df_raw['Amount'], errors='coerce').sum():,.0f}")
    col3.metric("Date Range", f"{df_raw['Date'].iloc[0]} → {df_raw['Date'].iloc[-1]}")

    st.divider()

    # ── Run Detection ──
    st.subheader("🔍 Running Anomaly Detection")

    detector = AnomalyDetector()
    detector.model.contamination = contamination / 100

    with st.spinner("Training Isolation Forest..."):
        # Save uploaded data temporarily
        os.makedirs("data", exist_ok=True)
        df_raw.to_csv("data/temp_upload.csv", index=False)
        if 'detection_result' not in st.session_state:
            result = detector.train("data/temp_upload.csv")
            st.session_state['detection_result'] = result
        else:
            result = st.session_state['detection_result']

    if result is None:
        st.error("Detection failed. Check your CSV format.")
    else:
        df_full, anomalies = result

        st.success(f"✅ Detected **{len(anomalies)} anomalies** out of {len(df_full)} transactions")

        # ── Anomaly Table ──
        st.subheader("🚨 Flagged Transactions")
        display_cols = ['Date', 'Amount', 'Category', 'Description', 'Anomaly_Score']
        available_cols = [c for c in display_cols if c in anomalies.columns]
        st.dataframe(
            anomalies[available_cols].sort_values('Anomaly_Score'),
            use_container_width=True
        )

        st.divider()

        # ── Visualizations ──
        st.subheader("📊 Spending Overview")

        tab1, tab2, tab3 = st.tabs(["Time Series", "Category Breakdown", "Anomaly Scores"])

        with tab1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_full['Date'], y=df_full['Amount'],
                mode='lines', name='All Transactions',
                line=dict(color='steelblue', width=1.5)
            ))
            if not anomalies.empty:
                fig.add_trace(go.Scatter(
                    x=anomalies['Date'], y=anomalies['Amount'],
                    mode='markers', name='Anomalies',
                    marker=dict(color='red', size=10, symbol='x')
                ))
            fig.update_layout(
                title="Transaction Amounts Over Time",
                xaxis_title="Date", yaxis_title="Amount (₹)",
                template="plotly_white"
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            cat_spend = df_full.groupby('Category')['Amount'].sum().reset_index()
            fig2 = px.bar(
                cat_spend, x='Category', y='Amount',
                title="Total Spending by Category",
                color='Amount', color_continuous_scale='Blues',
                template="plotly_white"
            )
            st.plotly_chart(fig2, use_container_width=True)

        with tab3:
            fig3, ax = plt.subplots(figsize=(8, 4))
            df_full['Anomaly_Score'].hist(bins=40, ax=ax, color='steelblue', edgecolor='white', alpha=0.8)
            ax.axvline(anomalies['Anomaly_Score'].max(), color='red', linestyle='--', label='Anomaly threshold')
            ax.set_title("Anomaly Score Distribution")
            ax.set_xlabel("Anomaly Score (lower = more anomalous)")
            ax.set_ylabel("Frequency")
            ax.legend()
            st.pyplot(fig3)

        st.divider()

        # ── Gemini AI Summary ──
        st.subheader("🤖 AI-Generated Spending Summary")

        if st.button("Generate AI Summary"):
            with st.spinner("Asking Gemini..."):
                anomaly_details = anomalies[available_cols].to_string(index=False) if not anomalies.empty else "No anomalies detected."
                prompt = f"""
You are a personal finance assistant. Analyse the following flagged unusual transactions 
from a user's bank statement and provide:

1. A plain-English summary of what looks suspicious and why
2. Possible explanations for each flagged transaction
3. 2-3 actionable tips the user can take to monitor their spending better

Flagged transactions:
{anomaly_details}

Keep the tone friendly, helpful, and concise. Use Indian Rupee (₹) for amounts.
"""
                summary = ask_gemini(prompt)
                st.markdown(summary)
                st.session_state['last_summary'] = summary

        st.divider()

        # ── PDF Report ──
        st.subheader("📄 Download Report")
        if st.button("Generate PDF Report"):
            summary_text = st.session_state.get('last_summary', 'Run AI Summary first for a detailed narrative.')
            with st.spinner("Generating PDF..."):
                path = generate_pdf(df_full, anomalies, summary_text)
            with open(path, "rb") as f:
                st.download_button(
                    "⬇️ Download Anomaly Report",
                    f,
                    file_name="finance_anomaly_report.pdf",
                    mime="application/pdf"
                )

        st.divider()

        # ── Q&A Chatbot ──
        st.subheader("💬 Ask About Your Spending")
        st.caption("Ask anything about your transactions — powered by Gemini")

        user_q = st.text_input("Your question:", placeholder="e.g. Which category do I overspend in?")

        if user_q:
            with st.spinner("Thinking..."):
                context = df_full.groupby('Category')['Amount'].describe().to_string()
                anomaly_summary = f"There are {len(anomalies)} flagged anomalies totalling ₹{anomalies['Amount'].sum():,.0f}."
                qa_prompt = f"""
You are a helpful personal finance assistant. 
Here is a summary of the user's spending data:
{context}

{anomaly_summary}

User question: {user_q}

Answer clearly and concisely. Use ₹ for currency.
"""
                answer = ask_gemini(qa_prompt)
                save_chat(user_q, answer)
                st.write(f"**You:** {user_q}")
                st.write(f"**Assistant:** {answer}")

        # Chat history expander
        with st.expander("🕘 Chat History"):
            for u, b, ts in fetch_chat():
                st.markdown(f"**[{ts}] You:** {u}")
                st.markdown(f"**Assistant:** {b}")
                st.divider()

else:
    st.info("👆 Upload a CSV or load the sample dataset to get started.")
    st.markdown("""
**Expected CSV format:**
```
Date,Amount,Category,Description
2024-01-01,450.00,Food,Swiggy
2024-01-02,1200.00,Shopping,Amazon
...
```
""")
