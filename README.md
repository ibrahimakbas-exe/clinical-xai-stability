# Clinical Tabular XAI Stability

Klinik tablosal verilerde eksik veri doldurma (`Median`, `KNN`, `MICE`) ve sınıf dengesizliği (`None`, `Class-Weight`, `SMOTE`) ön işleme etkileşiminin, ağaç tabanlı modellerdeki (`Random Forest`, `XGBoost`, `LightGBM`) **TreeSHAP** açıklama kararlılığına etkisini inceleyen tekrar üretilebilir deney reposu.

## Proje Yapısı
```text
clinical-xai-stability/
├── data/               # 4 gerçek klinik CSV veri seti
├── docs/               # Akademik Proje İlerleme Belgesi (.docx)
├── notebooks/          # 01_eda.ipynb
├── reports/figures/    # eda_4datasets_overview.png
├── src/                # download_data.py, eda_and_audit.py
├── requirements.txt
├── setup_and_push.ps1  # Tek komutla git init & push scripti
└── README.md
```

## Veri Setleri
* **Chronic Kidney Disease (CKD)** — UCI ID: 336 (400×25, CC BY 4.0)
* **Cervical Cancer Risk Factors** — UCI ID: 383 (858×36, CC BY 4.0)
* **Pima Indians Diabetes** — OpenML / NIDDK (768×9)
* **Framingham Heart Study** — Kaggle (4.240×16)

## Kurulum ve Çalıştırma
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/eda_and_audit.py
```
