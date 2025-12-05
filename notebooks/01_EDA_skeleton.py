# notebooks/01_EDA_skeleton.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.etl import run_etl

# Rodar ETL para garantir processed
run_etl()

df = pd.read_csv('data/processed/processed_v1.csv')
print(df.head())

# distribuições
numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
df[numeric_cols].hist(bins=20, figsize=(12,8))
plt.tight_layout()
plt.savefig('reports/figures/hist_numeric.png')

# heatmap de correlação
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, fmt='.2f')
plt.savefig('reports/figures/corr_heatmap.png')
