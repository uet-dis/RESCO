"""Small synthetic integration test; not benchmark-dataset evidence."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from resco.classifier import fit_classifier
from resco.audit import audit
from resco.classifier_comparison import run as compare_classifiers
from resco.compare import run
from resco.benchmark import benchmark
from resco.hnsw import run as compare_hnsw
from resco.baseline_artifacts import evaluate as evaluate_artifact
from resco.provenance import split_digest
from resco.config import write_json
from resco.config import load_config
from resco.evaluation import evaluate_seed
from resco.inference import FrozenRESCO
from resco.openset_data import build_graphs, fit_scaler, save_data, data_folder
from resco.training import train_seed
from resco.verify import validate


class PipelineTest(unittest.TestCase):
    def test_end_to_end_and_no_test_files_at_inference(self):
        dataset = "NF-UNSW-NB15-v2"
        rng = np.random.default_rng(42)
        row = 0
        def part(n, unknown=False):
            nonlocal row
            labels = np.full(n, "U") if unknown else np.where(np.arange(n)%2, "A", "Benign")
            x = rng.normal(0,.2,(n,2)) + np.where(labels=="U",3.,np.where(labels=="A",1.,0.))[:,None]
            ids = np.arange(row,row+n)
            row += n
            return pd.DataFrame(dict(IPV4_SRC_ADDR=np.where(ids%5==0,"c","a"),
                IPV4_DST_ADDR=np.where(ids%3==0,"a","b"),Attack=labels,row_id=ids,x=x[:,0],y=x[:,1]))
        parts = dict(train=part(200),val_sel=part(40),val_thr=part(40),test_known=part(40),test_unknown=part(20,True))
        parts["test_unknown"]["IPV4_SRC_ADDR"]="new"
        features=["x","y"]
        scaler=fit_scaler(parts["train"],features)
        graphs,meta=build_graphs(parts,scaler,features,[-10.,10.])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            save_data(dataset,graphs,meta,root)
            validate(graphs,meta)
            torch.manual_seed(42)
            folder=data_folder(dataset,root)
            # Fitting must not even require test files or calibration tensors.
            for name in ("val_thr","test_known","test_unknown"):
                (folder/f"{name}.pt").unlink()
            for encoder in ("resco","flow-only"):
                train_seed(dataset,encoder,1,root,epochs=2,patience=1,device="cpu")
                fit_classifier(dataset,encoder,1,root,"cpu")
            save_data(dataset,graphs,meta,root)
            out=evaluate_seed(dataset,"resco",1,root)
            raw=run(dataset,1,"raw",root,"cpu")
            direct=run(dataset,1,"direct",root,"cpu")
            fallback=run(dataset,1,"fallback",root,"cpu")
            for result in (out,raw,direct,fallback):
                self.assertTrue(0 <= result["kp1_all"] <= 1)
                self.assertTrue(0 <= result["calibration_frr"] <= 1)
            # Comparison runs carry the same code, data, and split record as the evaluation.
            for result in (raw,direct,fallback):
                record=result["provenance"]
                for key in ("commit","dirty","environment","fit_fingerprint","split_digests"):
                    self.assertEqual(record[key],out["provenance"][key])
                self.assertEqual(record["threshold"]["rule"],"global")
            self.assertEqual(raw["provenance"]["models"]["bank_row_digest"],out["provenance"]["bank_row_digest"])
            self.assertEqual(fallback["provenance"]["models"]["resco"]["encoder_fingerprint"],
                             out["provenance"]["encoder_fingerprint"])
            timing=benchmark(dataset,1,root,"cpu",n=3,batch_size=2,repeats=2)
            self.assertGreater(timing["encoder_only"]["cache_role_payload_bytes"],0)
            # Frozen inference uses the evaluation bank rows, model and splits.
            for key in ("encoder_fingerprint","bank_row_digest","fit_fingerprint","split_digests"):
                self.assertEqual(timing["provenance"][key],out["provenance"][key])
            # Numerical invariance at a fixed bank and threshold; label flips only next to the threshold.
            self.assertEqual(timing["flips"],timing["flips_near_threshold"])
            for key in ("single_batch_max_score_error","permuted_max_score_error",
                        "cached_uncached_max_embedding_error","cached_uncached_max_score_error"):
                self.assertLessEqual(timing[key],1e-4)
            approx=compare_hnsw(dataset,1,root,"cpu",links=8,ef_search=32,ef_construction=40)
            fixed=approx["comparisons"]["fixed_exact_threshold"]
            self.assertEqual(fixed["metrics"]["tau"],approx["exact"]["tau"])
            for a in fixed["agreement"].values():
                self.assertEqual(a["rejection_agreement"],a["final_label_agreement"])
            # A toy scalar rejector artifact; not an implementation or result of EFC.
            directory=root/"toy_artifact"
            directory.mkdir()
            names=("val_thr","test_known","test_unknown")
            manifest=dict(dataset=dataset,classes=meta["classes"],fit_fingerprint=meta["fit_fingerprint"],
                          split_digests={n:split_digest(graphs[n]) for n in names},
                          method="synthetic_scalar",seed=1,score_direction="higher_is_unknown",
                          training_config={"toy":True},original_tau=.5,original_tau_source="synthetic")
            write_json(directory/"manifest.json",manifest)
            for n in names:
                g=graphs[n]
                np.savez(directory/f"{n}.npz",row_id=g["row_id"].numpy(),
                         score=np.linspace(0.,1.,len(g["y"])),prediction=np.zeros(len(g["y"]),dtype=int))
            for mode in ("original","recalibrated"):
                report=evaluate_artifact(dataset,directory,root,mode)
                self.assertEqual(report["calibration_mode"],mode)
            manifest["fit_fingerprint"]="wrong"
            write_json(directory/"manifest.json",manifest)
            with self.assertRaises(ValueError):
                evaluate_artifact(dataset,directory,root,"original")
            folder=data_folder(dataset,root)
            (folder/"test_known.pt").unlink()
            (folder/"test_unknown.pt").unlink()
            diagnostic=audit(dataset,1,per_bin=3,device="cpu",root=root)
            self.assertGreater(diagnostic["probes"],0)
            self.assertEqual(diagnostic["support_guarded_flips"],0)
            comparison=compare_classifiers(dataset,1,root,"cpu")
            self.assertEqual(comparison["training_head"]["name"],"MLP training head")
            self.assertEqual(comparison["downstream"][0]["name"],"ET")
            (folder/"val_thr.pt").unlink()
            self.assertEqual(compare_classifiers(dataset,1,root,"cpu")["training_head"],comparison["training_head"])
            torch.save(graphs["val_thr"],folder/"val_thr.pt")
            state=FrozenRESCO.from_dataset(dataset,1,root,"cpu","cpu")
            self.assertEqual(len(state.predict_batch([],[],[])[0]),0)
            with self.assertRaises(ValueError):
                state.predict_preprocessed([-1],[0],[[0.,0.]])
            with self.assertRaises(ValueError):
                state.predict_preprocessed([0],[0],[[np.nan,0.]])
            known=parts["test_known"].iloc[0]
            q=[known.x,known.y]
            label,score=state.predict_one(known.IPV4_SRC_ADDR,known.IPV4_DST_ADDR,q)
            labels,scores=state.predict_batch([known.IPV4_SRC_ADDR,"unseen"],[known.IPV4_DST_ADDR,"unseen"],[q,q])
            self.assertEqual(label,labels[0])
            np.testing.assert_allclose(score,scores[0],atol=1e-3)
            # Duplicate, reordered and role-missing queries: no query affects another one.
            src=[known.IPV4_SRC_ADDR,known.IPV4_SRC_ADDR,"unseen",known.IPV4_SRC_ADDR]
            dst=[known.IPV4_DST_ADDR,known.IPV4_DST_ADDR,known.IPV4_DST_ADDR,"unseen"]
            labels,scores=state.predict_batch(src,dst,[q]*4)
            back_labels,back_scores=state.predict_batch(src[::-1],dst[::-1],[q]*4)
            self.assertEqual(labels[0],labels[1])
            np.testing.assert_allclose(scores[0],scores[1],atol=1e-6)
            np.testing.assert_array_equal(labels,back_labels[::-1])
            np.testing.assert_allclose(scores,back_scores[::-1],atol=1e-6)
            for i in (2,3):
                self.assertEqual(state.predict_one(src[i],dst[i],q)[0],labels[i])
                self.assertTrue(np.isfinite(scores[i]) and 0 <= labels[i] <= len(meta["classes"]))
            print("Synthetic pipeline passed: fit, evaluation, raw baseline, fallback, standalone inference without test files.")
