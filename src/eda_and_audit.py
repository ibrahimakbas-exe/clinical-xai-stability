import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("reports/figures", exist_ok=True)

# 1. CKD Denetimi
ckd = pd.read_csv("data/ckd.csv", na_values=["?", " ?", "? ", "NA", ""])
print("=== CKD ===")
print("Shape:", ckd.shape, "| Duplicates:", ckd.duplicated().sum())
for col in ckd.select_dtypes(include="object").columns:
    bad = [v for v in ckd[col].dropna().unique() if v != v.strip()]
    if bad:
        print(f"  Gizli bosluk/tab ({col}): {bad}")
ckd_cls = ckd["class"].str.strip().value_counts()
ckd_ir = ckd_cls.max() / ckd_cls.min()
ckd_row_miss = ckd.isnull().any(axis=1).mean() * 100
ckd_feat_miss = ckd.iloc[:, :-1].isnull().sum().sum() / ckd.iloc[:, :-1].size * 100
print(f"Class: {ckd_cls.to_dict()} | IR: {ckd_ir:.2f}:1 | Row miss: {ckd_row_miss:.2f}% | Feat miss: {ckd_feat_miss:.2f}%\n")

# 2. Cervical Cancer Denetimi
cc = pd.read_csv("data/cervical_cancer.csv", na_values=["?", " ?", "? ", "NA", ""])
print("=== CERVICAL CANCER ===")
print("Shape:", cc.shape, "| Duplicates:", cc.duplicated().sum())
zero_var = [c for c in cc.columns if cc[c].nunique(dropna=True) <= 1]
print("Sifir varyans:", zero_var)
cc_cls = cc["Biopsy"].value_counts()
cc_ir = cc_cls[0] / cc_cls[1]
cc_row_miss = cc.isnull().any(axis=1).mean() * 100
drop_cols = [
    "STDs: Time since first diagnosis",
    "STDs: Time since last diagnosis",
    "Hinselmann", "Schiller", "Citology", "Biopsy"
] + zero_var
cc_feat = cc.drop(columns=drop_cols)
cc_feat_miss = cc_feat.isnull().sum().sum() / cc_feat.size * 100
print(f"Biopsy: {cc_cls.to_dict()} | IR: {cc_ir:.2f}:1 | Raw row miss: {cc_row_miss:.2f}% | Clean feat miss: {cc_feat_miss:.2f}%\n")

# 3. Pima Diabetes Denetimi (Biyolojik Sifirlar -> NaN)
pima = pd.read_csv("data/pima_diabetes.csv")
print("=== PIMA DIABETES ===")
print("Shape:", pima.shape, "| Duplicates:", pima.duplicated().sum())
bio_cols = ["plas", "pres", "skin", "insu", "mass"]
pima_nan = pima.copy()
pima_nan[bio_cols] = pima_nan[bio_cols].replace(0, np.nan)
pima_cls = pima["class"].value_counts()
pima_ir = pima_cls.max() / pima_cls.min()
pima_row_miss = pima_nan[bio_cols].isnull().any(axis=1).mean() * 100
pima_feat_miss = pima_nan.iloc[:, :-1].isnull().sum().sum() / pima_nan.iloc[:, :-1].size * 100
print(f"Class: {pima_cls.to_dict()} | IR: {pima_ir:.2f}:1 | Bio-zero row miss: {pima_row_miss:.2f}% | Feat miss: {pima_feat_miss:.2f}%\n")

# 4. Framingham Denetimi
fram = pd.read_csv("data/framingham.csv")
print("=== FRAMINGHAM ===")
print("Shape:", fram.shape, "| Duplicates:", fram.duplicated().sum())
fram_cls = fram["TenYearCHD"].value_counts()
fram_ir = fram_cls[0] / fram_cls[1]
fram_row_miss = fram.isnull().any(axis=1).mean() * 100
fram_feat_miss = fram.iloc[:, :-1].isnull().sum().sum() / fram.iloc[:, :-1].size * 100
print(f"TenYearCHD: {fram_cls.to_dict()} | IR: {fram_ir:.2f}:1 | Row miss: {fram_row_miss:.2f}% | Feat miss: {fram_feat_miss:.2f}%\n")

# 5. EDA Ozet Grafigi
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

datasets = [
    f"CKD\n(n={len(ckd)})",
    f"Cervical Cancer\n(n={len(cc)})",
    f"Pima Diabetes\n(n={len(pima)})",
    f"Framingham\n(n={len(fram)})"
]
raw_miss_rows = [ckd_row_miss, cc_row_miss, pima_row_miss, fram_row_miss]
feat_miss_cells = [ckd_feat_miss, cc_feat_miss, pima_feat_miss, fram_feat_miss]

x = np.arange(len(datasets))
w = 0.36
b1 = axes[0].bar(x - w/2, raw_miss_rows, width=w, label="En az 1 eksik iceren satir (%)", color="#4a86e8")
b2 = axes[0].bar(x + w/2, feat_miss_cells, width=w, label="Ozellik hucresi eksiklik orani (%)", color="#ffad47")
axes[0].set_title("Veri Setlerine Gore Eksik Veri Profili", fontsize=11, fontweight="bold")
axes[0].set_xticks(x)
axes[0].set_xticklabels(datasets, fontsize=9)
axes[0].set_ylabel("Oran (%)")
axes[0].set_ylim(0, 108)
axes[0].legend(fontsize=8.5, loc="upper right")
axes[0].grid(axis="y", linestyle="--", alpha=0.4)
for bar in list(b1) + list(b2):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=8)

ir_vals = [ckd_ir, cc_ir, pima_ir, fram_ir]
min_pct = [
    ckd_cls.min() / len(ckd) * 100,
    cc_cls[1] / len(cc) * 100,
    pima_cls.min() / len(pima) * 100,
    fram_cls[1] / len(fram) * 100
]
bars = axes[1].bar(x, ir_vals, width=0.52, color=["#16a765", "#fb4c2f", "#2da2bb", "#a479e2"])
axes[1].set_title("Sinif Dengesizligi Orani (IR = Cogunluk / Azinlik)", fontsize=11, fontweight="bold")
axes[1].set_xticks(x)
axes[1].set_xticklabels(datasets, fontsize=9)
axes[1].set_ylabel("Dengesizlik Orani (IR)")
axes[1].set_ylim(0, 17.5)
axes[1].grid(axis="y", linestyle="--", alpha=0.4)
for bar, mp in zip(bars, min_pct):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.35, f"IR: {bar.get_height():.2f}:1\n(Azinlik: %{mp:.1f})", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("reports/figures/eda_4datasets_overview.png", dpi=150, bbox_inches="tight")
print("Grafik kaydedildi: reports/figures/eda_4datasets_overview.png")
