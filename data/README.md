# Data access
Copy the four original CSVs from your local v1.3 archive into this directory (do not commit them). SHA-256 checksums are recorded in `checksums.json`.

- `ckd.csv`: UCI Chronic Kidney Disease, https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease
- `cervical_cancer.csv`: UCI Cervical Cancer (Risk Factors), https://archive.ics.uci.edu/dataset/383/cervical+cancer+risk+factors
- `pima_diabetes.csv`: OpenML diabetes, https://www.openml.org/d/37
- `framingham.csv`: Kaggle Framingham dataset; exact original listing/version and redistribution terms have not been verified. Use your original local file.

`python src/download_data.py` is an optional retrieval helper for the first three datasets; downloaded variants may differ from the original hashes or schema. Check before using. No redistribution license is asserted for the original CSVs.
