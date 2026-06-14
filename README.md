# 💰 Personal Finance Anomaly Spotter

An intelligent personal finance tool that detects unusual spending in your bank statement using **Isolation Forest ML** and explains flagged transactions in plain English using **Gemini AI**.

## Features
- Upload any bank statement CSV
- Isolation Forest anomaly detection
- Interactive time-series + category visualizations (Plotly)
- AI-generated spending summary (Gemini)
- Q&A chatbot about your own data
- Downloadable PDF audit report
- Chat history stored in SQLite

## Tech Stack
`Python` · `Scikit-learn` · `Streamlit` · `Plotly` · `Gemini API` · `SQLite` · `FPDF`

## Setup

### 1. Clone and enter the project
```bash
git clone <your-repo-url>
cd finance-anomaly-spotter
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your Gemini API key
Edit `.streamlit/secrets.toml`:
```toml
GEMINI_API_KEY = "your-key-here"
```
Get a free key at: https://aistudio.google.com/app/apikey

### 5. Generate sample data
```bash
python generate_data.py
```

### 6. Run the app
```bash
streamlit run app.py
```

## CSV Format
```
Date,Amount,Category,Description
2024-01-01,450.00,Food,Swiggy
2024-01-02,1200.00,Shopping,Amazon
```
