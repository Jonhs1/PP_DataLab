# src/train.py
import pandas as pd
import joblib
import os
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

def load_data(path: str):
    df = pd.read_csv(path)
    return df

def prepare_X_y(df: pd.DataFrame):
    df = df.copy()
    if 'customer_id' in df.columns:
        df = df.drop('customer_id', axis=1)
    if 'churn' not in df.columns:
        raise ValueError('Target column churn not found')
    X = df.drop('churn', axis=1)
    y = df['churn']
    return X, y

def train_model(data_path: str='data/processed/processed_v1.csv', model_out: str='models/best_model.joblib'):
    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    df = load_data(data_path)
    X, y = prepare_X_y(df)
    X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(random_state=42))
    ])

    param_grid = {
        'clf__n_estimators': [50, 100],
        'clf__max_depth': [None, 5, 10]
    }

    grid = GridSearchCV(pipe, param_grid, cv=3, scoring='f1', n_jobs=-1)
    grid.fit(X_train, y_train)

    best = grid.best_estimator_
    y_pred = best.predict(X_val)
    print('Best params:', grid.best_params_)
    print('Classification report:\n', classification_report(y_val, y_pred))
    if hasattr(best, 'predict_proba'):
        y_prob = best.predict_proba(X_val)[:,1]
        print('ROC AUC:', roc_auc_score(y_val, y_prob))

    joblib.dump(best, model_out)
    print(f'Model saved to {model_out}')

if __name__ == '__main__':
    train_model()
