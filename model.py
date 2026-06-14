import pandas as pd
import numpy as np
import os
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from joblib import dump, load


class AnomalyDetector:
    def __init__(self):
        self.categorical_features = ['Category', 'Description']
        self.numerical_features = ['Amount', 'Day_of_Week', 'Day_of_Month']

        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), self.numerical_features),
                ('cat', OneHotEncoder(handle_unknown='ignore'), self.categorical_features)
            ]
        )
        self.model = IsolationForest(
            n_estimators=200,
            contamination=0.05,
            random_state=42
        )

    def load_and_clean(self, filepath):
        df = pd.read_csv(filepath)

        # Parse date
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df.dropna(subset=['Date'], inplace=True)

        # Ensure numeric amount
        df['Amount'] = pd.to_numeric(df['Amount'], errors='coerce')
        df.dropna(subset=['Amount'], inplace=True)

        # Derive time features if not present
        if 'Day_of_Week' not in df.columns:
            df['Day_of_Week'] = df['Date'].dt.dayofweek
        if 'Day_of_Month' not in df.columns:
            df['Day_of_Month'] = df['Date'].dt.day

        # Fill missing categoricals
        df['Category'] = df['Category'].fillna('Unknown')
        df['Description'] = df['Description'].fillna('Unknown')

        return df

    def train(self, filepath):
        df = self.load_and_clean(filepath)

        if df.empty:
            print("No valid data to train on.")
            return None

        features = df[self.numerical_features + self.categorical_features]
        processed = self.preprocessor.fit_transform(features)

        self.model.fit(processed)

        df['Anomaly_Score'] = self.model.decision_function(processed)
        df['Is_Anomaly'] = self.model.predict(processed)
        df['Is_Anomaly'] = df['Is_Anomaly'].map({1: 0, -1: 1})

        print(f"Total anomalies detected: {df['Is_Anomaly'].sum()}")

        # Save model artifacts
        os.makedirs('model', exist_ok=True)
        dump(self.model, 'model/model.joblib')
        dump(self.preprocessor, 'model/preprocessor.joblib')

        # Save anomalies
        anomalies = df[df['Is_Anomaly'] == 1].copy()
        os.makedirs('data', exist_ok=True)
        anomalies.to_csv('data/anomalies.csv', index=False)

        return df, anomalies

    def detect(self, df):
        """Run detection on a new dataframe using saved model."""
        if not os.path.exists('model/model.joblib'):
            print("Model not found. Please train first.")
            return None

        self.model = load('model/model.joblib')
        self.preprocessor = load('model/preprocessor.joblib')

        if isinstance(df, str):
            df = self.load_and_clean(df)

        features = df[self.numerical_features + self.categorical_features]
        processed = self.preprocessor.transform(features)

        df['Anomaly_Score'] = self.model.decision_function(processed)
        df['Is_Anomaly'] = self.model.predict(processed)
        df['Is_Anomaly'] = df['Is_Anomaly'].map({1: 0, -1: 1})

        anomalies = df[df['Is_Anomaly'] == 1].copy()
        anomalies.to_csv('data/anomalies.csv', index=False)

        return df, anomalies


if __name__ == "__main__":
    detector = AnomalyDetector()
    df, anomalies = detector.train('data/transactions.csv')
    print(anomalies[['Date', 'Amount', 'Category', 'Description', 'Anomaly_Score']].head())
