"""Descriptive interaction contrasts and all-pairs SHAP rank agreement."""
import argparse
from itertools import combinations
from pathlib import Path
import pandas as pd
from run_experiments import stability_metrics


def analyze(path):
    path = Path(path)
    imp = pd.read_csv(path / 'feature_importance.csv', keep_default_na=False, na_values=[''])
    pairs = []
    for key, g in imp.groupby(['dataset','fold','model']):
        wide = g.pivot(index='feature', columns=['imputation','imbalance'], values='importance').reindex(g['feature'].drop_duplicates())
        for a,b in combinations(wide.columns, 2):
            rho,tau,jac = stability_metrics(wide[a].values,wide[b].values)
            pairs.append(dict(dataset=key[0],fold=key[1],model=key[2],imputation_a=a[0],imbalance_a=a[1],imputation_b=b[0],imbalance_b=b[1],spearman_rho=rho,kendall_tau=tau,top5_jaccard=jac))
    pd.DataFrame(pairs).to_csv(path/'pairwise_stability.csv', index=False)
    stab = pd.read_csv(path/'stability_results.csv', keep_default_na=False, na_values=[''])
    ref = stab[['dataset','fold','model']].drop_duplicates().assign(imputation='Median',imbalance='None',spearman_rho=1.)
    wide = pd.concat([stab,ref]).pivot(index=['dataset','fold','model'],columns=['imputation','imbalance'],values='spearman_rho')
    rows=[]
    for i in ['KNN','Iterative']:
        for b in ['ClassW','SMOTE']:
            contrast=(wide[i,b]-wide[i,'None'])-(wide['Median',b]-wide['Median','None'])
            for (ds,fold,model),v in contrast.items():
                rows.append(dict(dataset=ds,fold=fold,model=model,imputation=i,imbalance=b,interaction_contrast=v))
    pd.DataFrame(rows).to_csv(path/'interaction_contrasts.csv',index=False)
    pd.DataFrame(rows).groupby(['dataset','model','imputation','imbalance']).interaction_contrast.agg(['mean','std','count']).to_csv(path/'summary_interactions.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--res-dir',default='reports/results'); analyze(p.parse_args().res_dir)
