import hashlib
import json
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
from sentrix_features import compute_window, prepare_metric_window, FeatureUnavailable
from sentrix_features.frozen.schema import CANDIDATES, METRIC_SIGNALS

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'sentrix-ml'))
from features import compute as training


def frames():
    rows=[]
    for s in CANDIDATES:
        for sig in METRIC_SIGNALS:
            for t in range(1000,1330,5):
                rows.append(dict(t=t,service=s,signal=sig,value=(1+(t%30)/20)*(3 if t>=1300 and s=='frontend' else 1)))
    spans=[]
    for t in range(1000,1330):
        spans.append(dict(t=float(t),service='frontend',dur_s=.02 if t<1300 else .2,parent_service=None,parent_dur_s=None,err=0,parent_err=None))
        spans.append(dict(t=float(t),service='checkoutservice',dur_s=.01,parent_service='frontend',parent_dur_s=.02,err=0,parent_err=0))
    logs=pd.DataFrame([dict(t=float(t),service='frontend',err=int(t%20==0)) for t in range(1000,1330)])
    return pd.DataFrame(rows),pd.DataFrame(spans),logs

class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest=json.loads((ROOT/'sentrix-ml/experiments/20261028-re2ob-v2-freeze/frozen.json').read_text())
        cls.rank=manifest['ranking']['features'];cls.det=manifest['detection']['features']

    def build(self,frames_):
        return compute_window(*frames_,1300,1330,1000,1300,self.rank,self.det)

    def test_exact_training_implementation_and_detection_aggregation(self):
        m,s,l=frames();result=self.build((m,s,l))
        starts=list(range(1000,1271,10))+[1300]
        w=pd.DataFrame({'w_start':starts,'w_end':np.array(starts)+30})
        f,_,_=training.node_features(w,training.metric_stats(m,w),*training.span_stats(s,w),training.log_stats(l,w),np.arange(len(w))<len(w)-1)
        current=f[f.meta_window==len(w)-1].set_index('meta_candidate')
        for name in self.det:
            c,agg=name.rsplit('__',1);expected=getattr(current[c],agg)()
            if np.isnan(expected):self.assertIsNone(result['detection'][name])
            else:self.assertAlmostEqual(result['detection'][name],expected)
        for svc in CANDIDATES:
            for c in self.rank:
                expected=current.loc[svc,c]
                if np.isnan(expected):self.assertIsNone(result['nodes'][svc][c])
                else:self.assertAlmostEqual(result['nodes'][svc][c],expected)

    def test_edges_match_training_edge_statistics(self):
        from sentrix_features import finish_window
        m,s,l=frames()
        result=finish_window(prepare_metric_window(m,1300,1330,1000,1300),s,l,self.rank,self.det,return_edges=True)
        self.assertEqual(result['nodes'],self.build((m,s,l))['nodes'])
        starts=list(range(1000,1271,10))+[1300]
        w=pd.DataFrame({'w_start':starts,'w_end':np.array(starts)+30})
        _,keys,arr=training.node_features(w,training.metric_stats(m,w),*training.span_stats(s,w),training.log_stats(l,w),np.arange(len(w))<len(w)-1)
        self.assertEqual([(e['source'],e['target']) for e in result['edges']],[k for k in keys if np.isfinite(arr[k]['p90'][:-1]).any()])
        edge=result['edges'][0]
        self.assertAlmostEqual(edge['p90'],arr[keys[0]]['p90'][-1])
        self.assertAlmostEqual(edge['base_p90'],float(np.nanmedian(arr[keys[0]]['p90'][:-1])))
        self.assertNotIn('edges',self.build((m,s,l)))

    def test_source_provenance_has_only_import_change(self):
        root=ROOT/'sentrix-features/sentrix_features/frozen'
        provenance=json.loads((root/'provenance.json').read_text())
        for name,expected in provenance['files'].items():
            original=(ROOT/'sentrix-ml/features'/name).read_bytes()
            self.assertEqual(hashlib.sha256(original).hexdigest(),expected)
            actual=(root/name).read_text()
            if name=='compute.py':actual=actual.replace('from .schema import','from features.schema import')
            self.assertEqual(actual,original.decode())

    def test_partial_sample_and_baseline_coverage_rejected(self):
        m,s,l=frames()
        partial=m[~((m.service=='frontend')&(m.signal=='cpu_cores')&(m.t>=1310))]
        with self.assertRaisesRegex(FeatureUnavailable,'INSUFFICIENT_METRIC_SAMPLES') as error:
            self.build((partial,s,l))
        self.assertEqual(error.exception.counts, {'frontend': {'cpu_cores': 2}})
        with self.assertRaisesRegex(FeatureUnavailable,'INSUFFICIENT_METRIC_SAMPLES'):
            self.build((m[m.t<1300],s,l))
        missing=m[~((m.service=='frontend')&(m.signal=='cpu_cores')&(m.t<1300))]
        with self.assertRaisesRegex(FeatureUnavailable,'BASELINE_METRIC_COVERAGE'):self.build((missing,s,l))

    def test_sparse_reference_masks_only_the_affected_signal(self):
        metrics, _, _ = frames()
        remove = (metrics.service=='frontend') & (metrics.signal=='cpu_cores') & (metrics.t<1020)
        _, stats = prepare_metric_window(metrics[~remove],1300,1330,1000,1300)
        self.assertEqual(stats[(0,'frontend')]['cpu_cores_n'],2)
        self.assertNotIn('cpu_cores_mean', stats[(0,'frontend')])
        self.assertIn('mem_limit_ratio_mean', stats[(0,'frontend')])
        self.assertIn('cpu_cores_mean', stats[(3,'frontend')])

    def test_unknown_log_counts_as_traffic_but_masks_only_its_window_error_rate(self):
        m,s,logs=frames()
        original=self.build((m,s,logs))
        logs.loc[logs.t==1300,'err']=np.nan
        result=self.build((m,s,logs))
        self.assertIsNone(result['detection']['f_log_err_rate__max'])
        self.assertEqual(result['detection']['f_log_rate_lr__max'],original['detection']['f_log_rate_lr__max'])
        logs.loc[logs.t==1300,'err']=1
        logs.loc[logs.t==1000,'err']=np.nan
        result=self.build((m,s,logs))
        self.assertEqual(result['detection']['f_log_err_rate__max'],original['detection']['f_log_err_rate__max'])

    def test_gap_remains_missing_and_future_samples_never_in_baseline(self):
        m,s,l=frames();missing=m[~((m.service=='frontend')&(m.t>=1300))]
        result=self.build((missing,s,l))
        self.assertIsNone(result['nodes']['frontend']['f_cm_cpu_cores_dmean'])
        newer=pd.concat([m,pd.DataFrame([dict(t=1500,service='frontend',signal='cpu_cores',value=9999)])])
        self.assertEqual(self.build((m,s,l)),self.build((newer,s,l)))

    def test_bad_bounds_duplicate_and_unknown_service_rejected(self):
        m,s,l=frames()
        with self.assertRaisesRegex(FeatureUnavailable,'INVALID_BASELINE'):compute_window(m,s,l,1300,1330,1100,1310,self.rank,self.det)
        with self.assertRaisesRegex(FeatureUnavailable,'INVALID_METRIC_SERIES'):self.build((pd.concat([m,m.iloc[:1]]),s,l))
        bad=m.copy();bad.loc[0,'service']='other'
        with self.assertRaisesRegex(FeatureUnavailable,'UNSUPPORTED_SERVICE'):self.build((bad,s,l))

if __name__=='__main__':unittest.main()
