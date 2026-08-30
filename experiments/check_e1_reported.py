from pathlib import Path
import json, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data/raw/OBLIVION_E1_Oracle_Feasibility_Reported'
meta=json.loads((D/'e1_metadata.json').read_text())
s=pd.read_csv(D/'e1_model_summary.csv')
q=pd.read_csv(D/'e1_same_input_query_width.csv')
r=pd.read_csv(D/'e1_cpu_runtime.csv')
n=meta['baseline_positions_including_query']; d=meta['d_model']; dff=meta['d_ff']
macs=4*n*d*d+2*n*n*d+2*n*d*dff
assert macs==meta['baseline_encoder_macs_per_example']==244800
assert abs(float(s.loc[s.model.str.startswith('Mini'),'relative_encoder_compute'].iloc[0])-0.252)<1e-12
assert list(q['query'])==['Q0','Q1','Q2','Q3']
assert abs(1-r.iloc[1]['wallclock_ms']/r.iloc[0]['wallclock_ms']-meta['reported_grouped_wallclock_reduction'])<1e-12
print('E1 aggregate record checks passed; no claim of sample-level rerun is made.')
