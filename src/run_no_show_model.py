import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

# Load the data
df = pd.read_excel('data/dummy_no_show_data_v2.xlsx')
print('Column names:', df.columns.tolist())


# Preprocessing
target_col = 'status'  # Use the correct target column name
if target_col in df.columns:
    df = df.dropna(subset=[target_col])
# Drop datetime columns before encoding
df = df.drop(['appt_datetime', 'created_datetime'], axis=1)
df = df.fillna(method='ffill')
df_encoded = pd.get_dummies(df, drop_first=True)

# Split features and target
    # Find the correct target column after encoding (e.g., 'status_No-Show')
target_col_encoded = [col for col in df_encoded.columns if col.startswith('status_')][0]
X = df_encoded.drop(target_col_encoded, axis=1)
y = df_encoded[target_col_encoded]

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train logistic regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Predict probabilities and evaluate
probs = model.predict_proba(X_test)[:, 1]
preds = (probs > 0.5).astype(int)
auc = roc_auc_score(y_test, probs)
acc = accuracy_score(y_test, preds)

print(f'ROC AUC: {auc:.3f}')
print(f'Accuracy: {acc:.3f}')

# Predict for first 5 test samples
new_probs = model.predict_proba(X_test[:5])[:, 1]
print('Predicted no-show probabilities for first 5 test samples:', new_probs)
