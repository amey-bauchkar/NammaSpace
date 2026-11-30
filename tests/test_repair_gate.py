from namma.afe.repair_gate import decide


def scores(values, psnr=20.0):
    return [{"lpips": v, "psnr": psnr} for v in values]


def test_accepts_only_a_clear_gain():
    before = scores([0.50] * 10)
    assert decide(before, scores([0.45] * 10))["accept"]
    assert not decide(before, scores([0.495] * 10))["accept"]                 # too small
    assert not decide(before, scores([0.40] * 9 + [0.56]))["accept"]          # one view clearly worse
    assert not decide(before, scores([0.40] * 7 + [0.51] * 3))["accept"]      # too few views better
    assert not decide(before, scores([0.45] * 10, psnr=19.0))["accept"]       # PSNR fell
    assert not decide(scores([0.5] * 3), scores([0.3] * 3))["accept"]         # too few views to judge
    assert not decide(before, scores([float("nan")] + [0.45] * 9))["accept"]
