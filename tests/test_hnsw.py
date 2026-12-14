import unittest
import numpy as np
from resco.hnsw import build_hnsw, agreements
from resco.rejector import fit_bank, knn_distance


class HNSWTest(unittest.TestCase):
    def test_shared_bank(self):
        rng=np.random.default_rng(4)
        bank=rng.normal(size=(100,8)).astype(np.float32)
        q=rng.normal(size=(20,8)).astype(np.float32)
        e=knn_distance(fit_bank(bank,"cpu"),q)[:,0]
        h=knn_distance(build_hnsw(bank,8,32,40),q)[:,0]
        self.assertTrue(np.all(h>=e-1e-5))
        a=agreements(e,h,np.zeros(len(q),dtype=int),.7,.7,2)
        self.assertEqual(a["rejection_agreement"],a["final_label_agreement"])
        self.assertEqual(a["exact_reject_approx_accept"],0)


if __name__=="__main__":
    unittest.main()
