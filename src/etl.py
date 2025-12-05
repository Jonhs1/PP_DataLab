# src/etl.py
import pandas as pd
import os
from sklearn.model_selection import train_test_split

def extract(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

def transform(df: pd.DataFrame) -> pd.DataFrame:
    # cópia defensiva
    df = df.copy()
    # remover duplicatas
    df = df.drop_duplicates()

    # preencher faltantes simples
    for col in ['age','tenure','monthly_charges','num_services']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median())

    # converter categóricas
    if 'gender' in df.columns:
        df['gender'] = df['gender'].fillna('U').astype(str)
    if 'contract_type' in df.columns:
        df['contract_type'] = df['contract_type'].fillna('unknown').astype(str)

    # One-hot encode simples
    df = pd.get_dummies(df, columns=['gender','contract_type'], drop_first=True)

    # target
    if 'churn' in df.columns:
        df['churn'] = df['churn'].astype(int)

    return df

def load(df: pd.DataFrame, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)

def run_etl(in_path: str='data/sample_dataset.csv', out_path: str='data/processed/processed_v1.csv'):
    df = extract(in_path)
    df_t = transform(df)
    load(df_t, out_path)
    print(f"ETL finished. Saved to {out_path}")

if __name__ == '__main__':
    run_etl()
