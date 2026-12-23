import numpy as np
from analysis.palm_motion import decompose


def test_rotation_and_articulation():
    a = np.random.default_rng(98).normal(size=(1,21,3))
    b = a @ np.array([[0.,1,0],[-1,0,0],[0,0,1]])+42
    turn, fingers, tips = decompose(a,b)
    np.testing.assert_allclose(turn,90,atol=1e-5)
    np.testing.assert_allclose(fingers,0,atol=1e-5)
    np.testing.assert_allclose(tips,0,atol=1e-5)
    c = a.copy()
    c[:,8,1] += 4
    turn, fingers, tips = decompose(a,c)
    np.testing.assert_allclose(turn,0,atol=1e-5)
    assert fingers.item()>0 and tips.item()>0
