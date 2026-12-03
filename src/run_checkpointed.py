"""Run each dataset/fold in a separate process; resume completed folds safely."""
import argparse, json, subprocess, sys
from pathlib import Path
import pandas as pd
from run_experiments import DATASET_LOADERS
FILES=['baseline_results.csv','perf_results.csv','stability_results.csv','noise_floor_results.csv','feature_importance.csv']
COUNTS=dict(zip(FILES[:4],[2,27,24,3]))
def valid(p):
    try:
        return all(len(pd.read_csv(p/f))==n for f,n in COUNTS.items()) and len(pd.read_csv(p/FILES[-1]))>0
    except (OSError,ValueError): return False

def main():
    p=argparse.ArgumentParser(); p.add_argument('--seed',type=int,default=42); p.add_argument('--folds',type=int,default=5); p.add_argument('--trees',type=int,default=100); p.add_argument('--shap-sample',type=int); p.add_argument('--data-dir',default='data'); p.add_argument('--out-dir',required=True); p.add_argument('--datasets',nargs='+',choices=list(DATASET_LOADERS),default=list(DATASET_LOADERS)); a=p.parse_args()
    root=Path(a.out_dir); root.mkdir(parents=True,exist_ok=True); meta=root/'protocol.json'; protocol=vars(a).copy(); protocol['data_dir']=str(Path(a.data_dir).resolve()); protocol.pop('out_dir')
    if meta.exists() and json.loads(meta.read_text())!=protocol: raise ValueError('Protocol mismatch: choose a new output directory')
    meta.write_text(json.dumps(protocol,indent=2)); parts=[]
    for ds in a.datasets:
        for fold in range(1,a.folds+1):
            dest=root/'checkpoints'/ds/str(fold); dest.mkdir(parents=True,exist_ok=True)
            if not valid(dest):
                cmd=[sys.executable,str(Path(__file__).with_name('run_experiments.py')),'--seed',str(a.seed),'--folds',str(a.folds),'--trees',str(a.trees),'--only-fold',str(fold),'--datasets',ds,'--data-dir',a.data_dir,'--out-dir',str(dest)]
                if a.shap_sample: cmd += ['--shap-sample',str(a.shap_sample)]
                with (dest/'run.log').open('w') as log: subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
                if not valid(dest): raise RuntimeError(f'Incomplete fold: {dest}')
            parts.append(dest); print(f'Validated {ds} fold {fold}',flush=True)
    for f in FILES: pd.concat([pd.read_csv(d/f,keep_default_na=False,na_values=['']) for d in parts],ignore_index=True).to_csv(root/f,index=False)
    for script,args in [('summarize_results.py',['--fig-dir',str(root)]),('analyze_factorial.py',[])]: subprocess.run([sys.executable,str(Path(__file__).with_name(script)),'--res-dir',str(root),*args],check=True)
if __name__=='__main__': main()
