from oblivion.data import available, load
from oblivion.reports import reproduce

def test_all_bundled_data_readable():
    for n in available():
        assert len(load(n))>0

def test_reproduce_outputs():
    t,f=reproduce()
    assert len(t)>=11 and len(f)>=11
    assert all(p.exists() and p.stat().st_size>0 for p in list(t.values())+list(f.values()))


def test_e1_aggregate_record():
    s=load("e1_summary")
    q=load("e1_queries")
    assert len(s)==2 and len(q)==4
    assert abs(float(s.loc[s["model"].str.contains("Mini-OBLIVION"),"relative_encoder_compute"].iloc[0])-0.252)<1e-12

def test_distilbert_pilot_primary_boundary():
    d=load("distilbert_emf1_runs")
    g=d[d["subset"]=="answer_present_bridge"].groupby("method")[["EM","F1","active_fraction"]].mean()
    assert g.loc["OBLIVION2","F1"] > g.loc["FullContext","F1"]
    assert g.loc["OBLIVION2","active_fraction"] < 0.20
    # Static2 comparison is deliberately not asserted as significant; the bundled bootstrap crosses zero.
