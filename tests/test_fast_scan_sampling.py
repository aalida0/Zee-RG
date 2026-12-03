import numpy as np
from gate2.fast_scan import sampling as S
NU = dict(s12=(.29, .33), s23=(.44, .58), s13=(.0207, .0241), dm21=(7.2e-5, 7.8e-5), dm3=(2.455e-3, 2.575e-3), delta_deg=(0.0, 360.0),
          gauss=dict(s12=(.308, .005), s13=(.0225, .00055), dm21=(7.5e-5, 1e-6), dm3=(2.51e-3, 1.8e-5)))
def d(o, ch, a, n): return S.draw(o, ch, a, n, NU, 3.58)

def test_shards_reproduce_the_stream_and_do_not_overlap():
    whole = d("NO", "highscale", 0, 64); a = d("NO", "highscale", 0, 24); b = d("NO", "highscale", 24, 40)
    for k in ("m1", "m2", "mH", "c", "dHA", "y_et", "eta", "s12", "m_light"):
        assert np.array_equal(whole[k], np.concatenate([a[k], b[k]]))
    assert len(set(whole["proposal_id"])) == 64
    assert not np.array_equal(d("NO", "lfv", 0, 8)["m1"], d("IO", "lfv", 0, 8)["m1"])      # streams differ by ordering and channel
    assert not np.array_equal(d("NO", "lfv", 0, 8)["m1"], d("NO", "broad", 0, 8)["m1"])

def test_ranges_and_strata():
    o = d("IO", "broad", 0, 4096)
    assert o["m2"].min() >= o["m1"].min() and (o["m2"] >= o["m1"]).all() and o["tb"].max() <= 3.58 and np.abs(o["c"]).max() < .1
    assert (o["m_light"] == 0).mean() > .1 and o["m_light"].max() <= .015 and (o["dHA"] < 0).any() and (o["dHA"] > 0).any()
    assert abs(o["tb"].min() - 0.1) < 0.02 and o["tb"].min() >= 0.1   # extended lower edge (TB_MIN)
    h = d("NO", "highscale", 0, 4096); assert (h["eta"][:, 0] >= .01).all() and h["m2"].max() / h["m1"].min() <= 3 * 2000 / 100

def test_sign_independent_of_magnitude():
    o = d("NO", "lfv", 0, 8192); big = np.abs(o["dHA"]) > 1e-2
    assert abs(np.mean(o["dHA"][big] > 0) - np.mean(o["dHA"][~big] > 0)) < .06
    bc = np.abs(o["c"]) > 1e-2; assert abs(np.mean(o["c"][bc] > 0) - np.mean(o["c"][~bc] > 0)) < .06
