import numpy as np
from gate2.fast_scan import sampling as S
NU = dict(s12=(.27, .35), s23=(.43, .6), s13=(.02, .024), dm21=(6.9e-5, 8.1e-5), dm3=(2.4e-3, 2.6e-3))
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
    h = d("NO", "highscale", 0, 4096); assert (h["eta"][:, 0] >= .01).all() and h["m2"].max() / h["m1"].min() <= 3 * 2000 / 100

def test_sign_independent_of_magnitude():
    o = d("NO", "lfv", 0, 8192); big = np.abs(o["dHA"]) > 1e-2
    assert abs(np.mean(o["dHA"][big] > 0) - np.mean(o["dHA"][~big] > 0)) < .06
    bc = np.abs(o["c"]) > 1e-2; assert abs(np.mean(o["c"][bc] > 0) - np.mean(o["c"][~bc] > 0)) < .06
