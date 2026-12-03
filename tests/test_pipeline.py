import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from run_experiments import impute_fold, resample_fold, stability_metrics

class PipelineTests(unittest.TestCase):
    def test_csv_none_label(self):
        from io import StringIO
        d=pd.read_csv(StringIO('imbalance,value\nNone,1\n'),keep_default_na=False,na_values=[''])
        self.assertEqual(d.imbalance.iloc[0],'None')
    def test_imputation_train_only(self):
        tr=pd.DataFrame({'x':[1.,3.,np.nan]}); te=pd.DataFrame({'x':[np.nan,1000.]})
        a,b=impute_fold(tr,te,[],'Median',42)
        self.assertEqual(b.x.iloc[0],2.)
    def test_category_levels(self):
        tr=pd.DataFrame({'x':[1.,2.,3.,4.,5.,6.],'education':[1.,2.,3.,4.,np.nan,4.]}); te=tr.copy()
        for method in ['Median','KNN','Iterative']:
            a,b=impute_fold(tr,te,['education'],method,42)
            self.assertTrue(set(a.education)<= {1,2,3,4})
            self.assertEqual(a.education.iloc[3],4)
    def test_smote(self):
        x=pd.DataFrame({'x':np.arange(10,dtype=float),'cat':[0,1]*5}); y=np.array([0]*7+[1]*3)
        a,b=resample_fold(x,y,['cat'],'SMOTE',42)
        self.assertEqual(np.bincount(b).tolist(),[7,7]); self.assertTrue(set(a.cat)<={0,1})
    def test_rank(self):
        self.assertTrue(np.allclose(stability_metrics([1,2,3],[1,2,3]),[1,1,1]))
if __name__=='__main__': unittest.main()
