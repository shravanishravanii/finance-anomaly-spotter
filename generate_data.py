import pandas as pd
import numpy as np
import os

np.random.seed(42)

n = 500
dates = pd.date_range('2024-01-01', periods=n, freq='D')

categories = ['Food', 'Transport', 'Shopping', 'Rent', 'Entertainment', 'Healthcare', 'Utilities']
descriptions = {
    'Food': ['Swiggy', 'Zomato', 'DMart', 'Big Bazaar', 'Local Restaurant'],
    'Transport': ['Ola', 'Uber', 'Rapido', 'IRCTC', 'Petrol Pump'],
    'Shopping': ['Amazon', 'Flipkart', 'Myntra', 'Meesho', 'Local Shop'],
    'Rent': ['House Rent', 'PG Payment'],
    'Entertainment': ['Netflix', 'Hotstar', 'BookMyShow', 'Spotify'],
    'Healthcare': ['Apollo Pharmacy', 'Practo', 'Lab Test'],
    'Utilities': ['Electricity Bill', 'Internet Bill', 'Mobile Recharge']
}

category_list = np.random.choice(categories, n)
description_list = [np.random.choice(descriptions[cat]) for cat in category_list]

# Normal spending amounts per category
amount_map = {
    'Food': (200, 100),
    'Transport': (150, 80),
    'Shopping': (800, 400),
    'Rent': (8000, 500),
    'Entertainment': (300, 100),
    'Healthcare': (500, 200),
    'Utilities': (600, 150)
}

amounts = np.array([
    abs(np.random.normal(amount_map[cat][0], amount_map[cat][1]))
    for cat in category_list
])

df = pd.DataFrame({
    'Date': dates,
    'Amount': amounts.round(2),
    'Category': category_list,
    'Description': description_list,
    'Day_of_Week': pd.DatetimeIndex(dates).dayofweek,
    'Day_of_Month': pd.DatetimeIndex(dates).day
})

# Inject obvious anomalies
df.loc[15, 'Amount'] = 55000
df.loc[15, 'Description'] = 'Unknown Merchant'
df.loc[15, 'Category'] = 'Shopping'

df.loc[120, 'Amount'] = 48000
df.loc[120, 'Description'] = 'Suspicious Transfer'
df.loc[120, 'Category'] = 'Shopping'

df.loc[300, 'Amount'] = 62000
df.loc[300, 'Description'] = 'Unknown Merchant'
df.loc[300, 'Category'] = 'Entertainment'

os.makedirs('data', exist_ok=True)
df.to_csv('data/transactions.csv', index=False)
print("✅ Dataset generated: data/transactions.csv")
print(df.head())
