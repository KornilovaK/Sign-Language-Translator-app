import unittest
import numpy as np
from analysis.classic_gate import ClassicalRecovery, OUT, features, decide


class Fixed:
    def predict(self,x):
        return np.tile([2.,1.,0.,3.,4.,5.,6.],(len(x),1))

    def predict_proba(self,x):
        return np.tile([0.,0.,.12,0.,0.,0.,0.],(len(x),1))


class GateTest(unittest.TestCase):
    def setUp(self):
        self.obj=ClassicalRecovery.__new__(ClassicalRecovery)
        self.obj.models={n:(Fixed(),Fixed()) for n in (11,21)}
        self.h=np.random.default_rng(4).random((2,21,21,2))
        self.w=self.h[:,:,0].copy()
        self.seen=np.ones((2,21),bool)
        self.seen[0,8:13]=False
        self.h[~self.seen]=np.nan

    def test_rejection_does_not_fill(self):
        a=self.obj.apply(self.h,self.w,self.seen,5,0)
        self.assertFalse(a['accepted'])
        self.assertFalse(a['imputed'].any())
        self.assertEqual(a['risk'],.12)
        self.assertEqual(a['window'],21)
        np.testing.assert_equal(a['points'],self.h)

    def test_accept_and_fallback(self):
        self.seen[1,0]=False
        a=self.obj.apply(self.h,self.w,self.seen,5,0,.15)
        self.assertTrue(a['accepted'])
        self.assertEqual(a['window'],11)
        self.assertEqual(a['imputed'].sum(),5)
        self.assertTrue(np.isfinite(a['points'][a['imputed']]).all())
        np.testing.assert_equal(a['points'][~a['imputed']],self.h[~a['imputed']])
        self.assertTrue(np.isnan(self.h[0,9]).all())

    def test_missing_context(self):
        self.seen[1,6]=False
        self.assertIsNone(self.obj.apply(self.h,self.w,self.seen,5,0)['risk'])

    def test_no_overwrite(self):
        with self.assertRaises(ValueError):
            self.obj.apply(self.h,self.w,self.seen,5,1)

    def test_hidden_features(self):
        a=self.h.copy()
        a[:,8:13]=123
        b=a.copy()
        b[:,8:13]=np.nan
        np.testing.assert_allclose(features(a,self.w,3),features(b,self.w,3),equal_nan=False)

    @unittest.skipUnless((OUT/'risk-11.cbm').exists(),'train both models first')
    def test_exported_models(self):
        obj=ClassicalRecovery()
        for n in (0,5):
            s=slice(n,21-n)
            a=obj.apply(self.h[:,s],self.w[:,s],self.seen[:,s],5,0,1.)
            self.assertEqual(a['window'],21-2*n)
            self.assertTrue(a['accepted'])
            self.assertTrue(0<=a['risk']<=1)
