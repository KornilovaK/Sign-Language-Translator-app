import unittest
from copy import deepcopy

from signscope.app import analyze, demo


class QualityTests(unittest.TestCase):
    def test_events(self):
        for name, frames in [('clean', []), ('gap', [20]), ('jump', [24]), ('swap', [18, 33])]:
            with self.subTest(name=name):
                original = demo(name)
                sample = deepcopy(original)
                result = analyze(sample)
                self.assertEqual([e['frame'] for e in result['events']], frames)
                self.assertEqual(original, sample)
                if name == 'swap':
                    self.assertEqual(len(set(result['preview'])), 1)
                if name == 'gap':
                    self.assertEqual(result['preview'][20], -1)

    def test_invalid_inputs(self):
        for key, value in [('aspect', 0), ('hands', []), ('masks', [[2, 0, 1]] * 48)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                analyze({**demo('clean'), key: value})

    def test_two_hands_and_masks(self):
        from signscope.app import arrays
        from signscope.tracking import track
        import numpy as np
        h,p,m,aspect=arrays(demo('clean'))
        h[:,1]=h[:,0]
        h[:,1,:,0]=1-h[:,0,:,0]
        m[:,1]=True
        p[:,16]=h[:,1,0]
        expected=np.zeros(len(h),dtype=bool)
        expected[8:21]=True
        h[expected]=h[expected,::-1]
        np.testing.assert_array_equal(track(h,p,m,aspect),expected)
        m[:,2]=False
        self.assertFalse(track(h,p,m,aspect).any())

    def test_actual_alternation(self):
        from signscope.app import arrays
        from signscope.tracking import track
        h,p,m,aspect=arrays(demo('clean'))
        h[27:,1]=h[27:,0]
        h[27:,1,:,0]=1-h[27:,0,:,0]
        p[27:,16]=h[27:,1,0]
        m[27:,:2]=[False,True]
        self.assertFalse(track(h,p,m,aspect).any())

    def test_pose_reversal_alone_is_not_a_hand_swap(self):
        from signscope.app import arrays
        from signscope.tracking import track
        import numpy as np
        h,p,m,aspect=arrays(demo('clean'))
        p[20:26,13:17]=p[20:26][:,[14,13,16,15]]
        self.assertFalse(track(h,p,m,aspect).any())
        h[20:26]=h[20:26,::-1]
        m[20:26,:2]=m[20:26,:2][:,::-1]
        np.testing.assert_array_equal(np.flatnonzero(track(h,p,m,aspect)), np.arange(20,26))
