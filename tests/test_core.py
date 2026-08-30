from oblivion.core import ObligationState, net_retirement_gain, should_retire, pairwise_proxy, relative_encoder_compute

def test_birth_death():
    s=ObligationState({"a","b"})
    t=s.update(births=["c"],discharges=["a"])
    assert t.obligations=={"b","c"} and t.step==1

def test_net_discharge():
    assert net_retirement_gain(100,10,5)==85
    assert should_retire(certificate_valid=True,keep_future_cost=100,verify_cost=10,transform_cost=5)
    assert not should_retire(certificate_valid=False,keep_future_cost=100,verify_cost=10,transform_cost=5)

def test_pairwise_proxy():
    assert abs(pairwise_proxy(10,2)-0.04)<1e-12

def test_compute_reduction():
    assert relative_encoder_compute(65,10) < 0.25
