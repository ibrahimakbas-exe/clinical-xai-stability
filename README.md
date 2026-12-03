# Clinical Tabular XAI Stability — v1.4

Klinik tablosal verilerde eksik veri doldurma ve sınıf dengesizliği stratejilerinin TreeSHAP özellik önem sıralamasına etkisi. Araştırma sorusu: Benzer tahmin performansı gösteren modellerde ön işleme kombinasyonları açıklama sıralamasını ne ölçüde değiştirir?

**Durum:** Doğrulanmış ön sonuçlar yalnızca CKD (seed 42, 5 kat) içindir. Dört veri setinin tamamı henüz yeniden çalıştırılmamıştır. v1.3 özetleri doğrulanamadığı için bu sürümden çıkarılmıştır. İlerleme raporu ayrı tutulmaktadır.

## Kurulum (Windows PowerShell)
Python 3.13.5 ile test edilmiştir. Diğer Python/OS sürümleri doğrulanmamıştır.
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# data/README.md uyarınca orijinal dört CSV'yi data/ klasörüne kopyalayın.
python -m unittest discover -s tests
python src/eda_and_audit.py
python src/run_experiments.py --seed 42 --folds 5 --out-dir reports/results/seed42_full
python src/summarize_results.py --res-dir reports/results/seed42_full --fig-dir reports/results/seed42_full
python src/analyze_factorial.py --res-dir reports/results/seed42_full
```
İsteğe bağlı notebook ve veri indirme bağımlılıkları: `pip install -r requirements-optional.txt`.
Farklı seed için farklı çıktı dizini kullanın. `--datasets ckd` ile tek veri seti seçilebilir.

## Deney protokolü
4 veri × 3 doldurma (Median/mode, KNN, IterativeImputer) × 3 dengeleme (None, ClassW, SMOTE/SMOTENC) × 3 model (RF, XGB, LGBM) × 5 stratified CV katı = 540 faktöriyel eğitim; 60 model-tohumu karşılaştırması ve 40 baseline eğitimi. Doldurma, ölçekleme ve yeniden örnekleme eğitim katında fit edilir. SMOTE öncesi sayısal özellikler standardize edilir, ardından orijinal ölçeğe dönülür. IterativeImputer tek doldurma yapar (MICE-style, multiple imputation değil). Kategorik değerler eğitimde gözlenen geçerli seviyelere eşlenir.

TreeSHAP: tree_path_dependent, raw model output; test katında mean absolute SHAP. Karşılaştırmalar aynı model ailesi ve kat içinde yapılır. Top-5 eşitliklerinde orijinal sütun sırası kullanılır. `pr_auc` CSV alanı sklearn average precision (AP) değeridir, trapezoidal PR-AUC değildir. Brier ve log-loss eklenmiştir. Tüm 36 konfigürasyon çifti ve farkların farkı biçiminde betimsel etkileşim kontrastları kaydedilir.

## Doğrulanmış CKD ön sonuçları
`reports/results/seed42_ckd/`: 135 faktöriyel, 15 tohum karşılaştırması, 10 baseline eğitimi; 120 referans karşılaştırması, 540 tüm-çift karşılaştırması, 60 etkileşim kontrastı. Ham fold sonuçları, özellik düzeyi SHAP önemleri, çalışma logu, sürümler ve özetler dahildir.
24/24 alternatif konfigürasyonun ortalama AP farkı referansa göre en fazla 0.01; bunların 12/24'ünde ortalama Spearman rho < 0.90 (en düşük 0.757). CKD performans tavanı nedeniyle bu sonuç istatistiksel bağımsızlık kanıtı değildir. Diğer veri setlerine genellenemez.

## Sınırlılıklar / açık işler
- Cervical ve Pima kısmi çalıştırmada sırasıyla 1 ve 2 kat tamamladı; Framingham tam katı bitirmedi. Süre sınırı nedeniyle tam sonuç yok; eski sonuçlar kullanılmıyor.
- CV katları/model konfigürasyonları bağımlıdır. Wilcoxon p-değerleri keşifseldir, doğrulayıcı çıkarım değildir; 4 veri setinde ilgili alt küme için 120 eşleşme beklenir (CKD'de 30).
- TreeSHAP arka planı model eğitimiyle değişebilir. Sabit interventional background duyarlılığı, çoklu seed, bootstrap, Dx özellikleri için ablation, hiperparametre ve eksiklik göstergesi duyarlılığı henüz yapılmadı.
- IterativeImputer yakınsama uyarıları loglarda korunur. Tam veri seti kaynak/lisans denetimi, özellikle Framingham, bekliyor. Ham CSV'ler repo paketine dahil değildir.
- CKD kategori kodları ve bazı veri temizleme kararları tüm veri seti şemasına dayanır; bunlar fold içi öğrenilen dönüşümler olarak sunulmamalıdır. Klinik nedensellik iddiası yoktur.

## v1.5 — four-dataset reduced pilot and resumable full experiment
The separate `pilot_10trees_2fold` directory contains a completed exploratory run: seed 42, 2 stratified folds, 10 trees, up to 32 fixed test observations per fold for SHAP (performance uses the entire test fold). 216 factorial fits, 24 noise fits, 16 baselines. 58/96 alternatives have absolute mean AP difference <= 0.01; 37/58 have rho < 0.90. These are pilot results, not the original five-fold protocol.

Resume the original full experiment locally using:
```powershell
python src/run_checkpointed.py --seed 42 --folds 5 --out-dir reports/results/seed42_full
```
Each completed fold is saved separately. Re-run the same command to resume. Keep separate directories for distinct protocols. The original full four-dataset experiment, multiple seeds, bootstrap, and sensitivity analyses remain incomplete.
