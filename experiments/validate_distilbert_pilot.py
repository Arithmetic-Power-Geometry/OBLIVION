from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'data/raw/HotpotQA_DistilBERT_EMF1_Pilot/results/run_level_summary.csv'
d=pd.read_csv(p)
g=d[d['subset']=='answer_present_bridge'].groupby('method')[['EM','F1','active_fraction']].mean()
assert abs(g.loc['FullContext','F1']-0.2330641414141414)<1e-3
assert abs(g.loc['Static2','F1']-0.4281265031265032)<1e-3
assert abs(g.loc['OBLIVION2','F1']-0.5246753246753246)<1e-3
assert 0.15 < g.loc['OBLIVION2','active_fraction'] < 0.17
b=pd.read_csv(ROOT/'data/raw/HotpotQA_DistilBERT_EMF1_Pilot/results/paired_bootstrap_aggregate.csv')
r=b[(b['subset']=='answer_present_bridge')&(b['metric']=='f1')&(b['baseline']=='FullContext')].iloc[0]
assert r['ci95_low']>0
print('DistilBERT pilot aggregate and bootstrap checks passed.')
