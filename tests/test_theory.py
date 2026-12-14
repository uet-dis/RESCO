import unittest
import numpy as np
import torch
from resco.theory import (pooling_distortion, profile_bound, support_embedding_bound,
                          support_score_bound, rejection_certificate, cache_payload_bytes, cache_break_even)
from resco.encoder import Encoder, leave_one_out_mean
from resco.inference import FrozenDirectionalEncoder
from resco.rejector import fit_bank, knn_distance, calibrate


class TheoryTests(unittest.TestCase):
    def test_pooling_identity_and_collision(self):
        o, i = np.array([[2.,4.]]), np.array([[0.,0.]])
        no, ni = np.array([2]), np.array([3])
        m = (no[:,None]*o+ni[:,None]*i)/(no+ni)[:,None]
        lhs = (no*np.sum((o-m)**2,axis=1)+ni*np.sum((i-m)**2,axis=1))/(no+ni)
        np.testing.assert_allclose(pooling_distortion(o,i,no,ni),lhs)
        u = np.array([[.5,-.5]])
        np.testing.assert_allclose((no[:,None]*(o+u)+ni[:,None]*(i-no[:,None]/ni[:,None]*u))/(no+ni)[:,None],m)

    def test_sharp_profile_bound(self):
        for n in (1,2,5,100):
            x = torch.full((1,3),-10.)
            mean = torch.full((1,3),10.-20./n)
            loo = leave_one_out_mean(mean,torch.tensor([n]),torch.tensor([0]),x)
            self.assertAlmostEqual(float(torch.linalg.vector_norm(loo-mean)),float(profile_bound(n,3)),places=4)

    def test_certificate_and_fixed_bank(self):
        z = np.array([[1.,0.],[0.,1.],[0.,0.]])
        other = np.array([[.99,.01],[.01,.99],[0.,0.]])
        d = np.linalg.norm(z-other,axis=1)
        beta = support_score_bound(z,d)
        bank = fit_bank(np.array([[1.,0.],[.9,.1]],np.float32),"cpu")
        r,r2 = (knn_distance(bank,v)[:,0] for v in (z,other))
        self.assertTrue(np.all(np.abs(r-r2)<=beta+1e-5))
        c = rejection_certificate(r,beta,.5)
        self.assertTrue(np.all((r[c["certified"]]>.5)==(r2[c["certified"]]>.5)))
        ties = rejection_certificate(np.array([.375,.625,.75]),np.array([.125,.125,.125]),.5)
        np.testing.assert_array_equal(ties["stable_acceptance"],[True,False,False])
        np.testing.assert_array_equal(ties["stable_rejection"],[False,False,True])
        np.testing.assert_allclose(support_embedding_bound([1,10],[2,20],1,2.,3.),[50.,7.])

    def test_known_only_calibration_and_k2(self):
        with self.assertRaises(ValueError):
            calibrate(np.array([.1,.2]),np.array([0,2]),2,0)
        with self.assertRaises(ValueError):
            calibrate(np.array([.1,.2]),np.array([-1,0]),2,0)
        rng = np.random.default_rng(8)
        z = rng.normal(size=(20,5))
        other = z + rng.normal(scale=.01,size=z.shape)
        bank = fit_bank(rng.normal(size=(30,5)), "cpu")
        r, q = (knn_distance(bank,v,(2,))[:,0] for v in (z,other))
        self.assertTrue(np.all(np.abs(r-q) <= support_score_bound(z,np.linalg.norm(z-other,axis=1))+1e-5))

    def test_high_support_reference_arithmetic(self):
        # The production profile accumulator is FP32; test the algebra separately in FP64.
        n=2**25+1
        x=torch.full((1,2),-10.,dtype=torch.float64)
        mean=torch.full((1,2),10.-20./n,dtype=torch.float64)
        loo=leave_one_out_mean(mean,torch.tensor([n],dtype=torch.int64),torch.tensor([0]),x)
        np.testing.assert_allclose(torch.linalg.vector_norm(loo-mean).item(),
                                   profile_bound(n,2),rtol=1e-7,atol=1e-14)
        z=np.array([[0.,0.],[1e-13,0.],[1.,0.]])
        d=np.array([0.,1e-13,0.])
        self.assertTrue(np.isfinite(support_score_bound(z,d)).all())

    def test_cold_start_and_cache_cost(self):
        net = Encoder(2,"resco",{"embedding_dim":4}).eval()
        means = (torch.zeros(1,2),torch.zeros(1,2))
        cache = FrozenDirectionalEncoder(net,(means,None))
        x = torch.tensor([[2.,3.],[1.,4.]])
        ids = torch.zeros(2,dtype=torch.long)
        z = cache.encode(ids,ids,x)
        cold_bias = cache.src[0]+cache.dst[0]+cache.bias
        torch.testing.assert_close(z,x@cache.wx.T+cold_bias)
        self.assertEqual(cache_payload_bytes(10,4),352)
        self.assertEqual(cache_break_even(2.,.5,.25),9)
        self.assertIsNone(cache_break_even(2.,.25,.5))


if __name__ == "__main__":
    unittest.main()
