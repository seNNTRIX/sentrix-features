"""Apply the frozen training implementation to explicit baseline/current windows."""
import numpy as np
import pandas as pd
from .frozen import compute, schema

FEATURE_VERSION='re2ob-v0-rel18-all58'

class FeatureUnavailable(ValueError):
    pass


class InsufficientMetricSamples(FeatureUnavailable):
    def __init__(self, counts):
        super().__init__('INSUFFICIENT_METRIC_SAMPLES')
        self.counts = counts


def validate_frame(frame, columns):
    if not set(columns)<=set(frame.columns):
        raise FeatureUnavailable('INVALID_CANONICAL_FRAME')
    if frame['t'].isna().any() or not np.isfinite(frame['t'].to_numpy(dtype=float)).all():
        raise FeatureUnavailable('INVALID_CANONICAL_TIME')
    if not set(frame['service'])<=set(schema.CANDIDATES):
        raise FeatureUnavailable('UNSUPPORTED_SERVICE')


def prepare_metric_window(metrics, start, end, baseline_start, baseline_end):
    if schema.WINDOW_SECONDS != 30:
        raise FeatureUnavailable('INCOMPATIBLE_WINDOW_CONFIGURATION')
    times=(start,end,baseline_start,baseline_end)
    if any(not np.isfinite(t) or t != int(t) or t % 10 for t in times) or end-start != 30 or baseline_end>start or baseline_end-baseline_start < 300 or baseline_start < 0:
        raise FeatureUnavailable('INVALID_BASELINE_WINDOW')
    # Baseline is explicitly selected by the operator; never infer healthy status from recency.
    starts=list(range(int(baseline_start),int(baseline_end)-29,10))+[int(start)]
    windows=pd.DataFrame({'w_start':starts,'w_end':np.array(starts)+30})
    validate_frame(metrics, ['t','service','signal','value'])
    # Metrics must have unique 5s samples. Never forward-fill Pod failure gaps.
    if metrics.duplicated(['t','service','signal']).any() or not set(metrics['signal'])<=set(schema.METRIC_SIGNALS):
        raise FeatureUnavailable('INVALID_METRIC_SERIES')
    if metrics['value'].isna().any() or not np.isfinite(metrics['value'].to_numpy(dtype=float)).all():
        raise FeatureUnavailable('INVALID_METRIC_VALUE')
    if (metrics['value']<0).any():
        raise FeatureUnavailable('INVALID_CANONICAL_VALUE')
    if not metrics['t'].between(start, end, inclusive='left').any():
        raise InsufficientMetricSamples({})
    stats=compute.metric_stats(metrics,windows)
    # Retain the training representation, while rejecting insufficient *observed* samples.
    sparse = {}
    for (window_index, service), record in stats.items():
        for signal in schema.METRIC_SIGNALS:
            if 0 < record.get(signal + '_n', 0) < 4:
                if window_index == len(windows) - 1:
                    sparse.setdefault(service, {})[signal] = record[signal + '_n']
                    continue
                # A sparse historical observation must not affect that signal's median or IQR.
                for statistic in ('mean', 'max', 'std', 'slope'):
                    record.pop(f'{signal}_{statistic}', None)
    if sparse:
        raise InsufficientMetricSamples(sparse)
    # All 11 candidate nodes are part of the frozen detector aggregation contract.
    for service in schema.CANDIDATES:
        for sig in ('cpu_cores','cpu_limit_ratio','mem_limit_ratio'):
            prior=[stats.get((i,service),{}).get(sig+'_n',0) for i in range(len(windows)-1)]
            if sum(n>=4 for n in prior)<4:
                raise FeatureUnavailable('BASELINE_METRIC_COVERAGE_INSUFFICIENT')
    return windows, stats


def finish_window(metric_window, spans, logs, ranking_columns, detection_columns, return_edges=False):
    """Features of the last (current) window. return_edges adds the per-edge client-side statistics used by the
    frozen statistical edge score (sentrix-ml evaluation/edge_rank.py): current calls/err/p90 and the median
    of p90 and err over the baseline windows, for edges with a finite baseline p90."""
    windows, stats = metric_window
    validate_frame(spans, ['t','dur_s','service','parent_service','parent_dur_s','err','parent_err'])
    validate_frame(logs, ['t','service','err'])
    if (spans['dur_s']<0).any():
        raise FeatureUnavailable('INVALID_CANONICAL_VALUE')
    base=np.arange(len(windows))<len(windows)-1
    if not logs['err'].dropna().isin([0, 1]).all():
        raise FeatureUnavailable('INVALID_CANONICAL_VALUE')
    unknown = logs['err'].isna()
    if unknown.any():
        # Preserve counts for every line. Mask the error rate of each affected window
        # before computing any baseline, relative features, or detector aggregates.
        log_stats = compute.log_stats(logs.assign(err=logs['err'].fillna(0)), windows)
        for service, group in logs[unknown].groupby('service'):
            times = np.sort(group['t'].to_numpy())
            affected = np.searchsorted(times, windows.w_end) > np.searchsorted(times, windows.w_start)
            for index in np.flatnonzero(affected):
                log_stats[(index, service)]['log_err_rate'] = np.nan
    else:
        log_stats = compute.log_stats(logs, windows)
    feats,edge_keys,edge_arr=compute.node_features(windows,stats,*compute.span_stats(spans,windows),log_stats,base)
    current=feats[feats.meta_window==len(windows)-1]
    if not set(ranking_columns)<=set(feats.columns):
        raise FeatureUnavailable('INCOMPATIBLE_FEATURE_SCHEMA')
    def value(x):
        return float(x) if np.isfinite(x) else None
    nodes={r.meta_candidate:{c:value(r[c]) for c in ranking_columns} for _,r in current.iterrows()}
    detection={}
    for name in detection_columns:
        col,agg=name.rsplit('__',1)
        if col not in current or agg not in ('max','mean'):
            raise FeatureUnavailable('INCOMPATIBLE_FEATURE_SCHEMA')
        detection[name]=value(current[col].max() if agg=='max' else current[col].mean())
    result={'featureSchemaVersion':FEATURE_VERSION,'nodes':nodes,'detection':detection}
    if return_edges:
        edges=[]
        for src,dst in edge_keys:
            arr=edge_arr[(src,dst)]
            with np.errstate(all='ignore'):
                base_p90=np.nanmedian(arr['p90'][base]) if np.isfinite(arr['p90'][base]).any() else np.nan
                base_err=np.nanmedian(arr['err'][base]) if np.isfinite(arr['err'][base]).any() else np.nan
            if not np.isfinite(base_p90):
                continue
            edges.append({'source':src,'target':dst,'calls':value(arr['calls'][-1]),'err':value(arr['err'][-1]),
                          'p90':value(arr['p90'][-1]),'base_p90':value(base_p90),'base_err':value(base_err)})
        result['edges']=edges
    return result


def compute_window(metrics, spans, logs, start, end, baseline_start, baseline_end, ranking_columns, detection_columns):
    metric_window = prepare_metric_window(metrics, start, end, baseline_start, baseline_end)
    return finish_window(metric_window, spans, logs, ranking_columns, detection_columns)
