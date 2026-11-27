import os
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.datasets import fetch_openml

os.makedirs("data", exist_ok=True)

# 1. Chronic Kidney Disease (UCI ID: 336)
ckd = fetch_ucirepo(id=336)
df_ckd = pd.concat([ckd.data.features, ckd.data.targets], axis=1)
df_ckd.to_csv("data/ckd.csv", index=False)
print("CKD kaydedildi:", df_ckd.shape)

# 2. Cervical Cancer Risk Factors (UCI ID: 383)
cervical = fetch_ucirepo(id=383)
df_cervical = pd.concat([cervical.data.features, cervical.data.targets], axis=1)
df_cervical.to_csv("data/cervical_cancer.csv", index=False)
print("Cervical Cancer kaydedildi:", df_cervical.shape)

# 3. Pima Indians Diabetes (OpenML)
pima = fetch_openml(name="diabetes", version=1, as_frame=True)
pima.frame.to_csv("data/pima_diabetes.csv", index=False)
print("Pima Diabetes kaydedildi:", pima.frame.shape)

print("Not: framingham.csv dosyasini Kaggle'dan indirip data/ klasorune koyunuz.")
