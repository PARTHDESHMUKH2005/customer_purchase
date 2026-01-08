import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from scipy.stats import zscore
df = pd.read_csv('data/customer_data.csv')
df.head()
df['Purchase'] = ((df['Time_on_Site']*0.4+df['Pages_Viewed']*0.3+df['Previous_Purchases']*1.2+ np.random.normal(0,1,200)) > 8).astype(int)

df['z_score'] = zscore(df[['Time_on_Site','Pages_Viewed','Previous_Purchases']].sum(axis=1))
df = df[df['z_score'].abs() < 3]
X = df.drop(['Purchase','z_score'], axis=1)
y = df['Purchase']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

import matplotlib.pyplot as plt


y_prob = model.predict_proba(X_test)[:, 1]

plt.hist(y_prob[y_test == 0], bins=20, alpha=0.6, label='No Purchase')
plt.hist(y_prob[y_test == 1], bins=20, alpha=0.6, label='Purchase')

plt.axvline(0.5, linestyle='--', label='Decision Threshold (0.5)')
plt.xlabel("Predicted Purchase Probability")
plt.ylabel("Number of Users")
plt.title("Predicted Probability Distribution")
plt.legend()
plt.show()