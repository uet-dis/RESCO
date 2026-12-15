"""Score external scalar-rejector artifacts on the common RESCO evaluation splits.

This adapter does not train or recreate missing external baseline algorithms.
Each artifact must provide candidate known-class predictions and unknown scores
(higher means more unknown), including E_thr. It refuses mismatched data or
unspecified calibration. For other decision mechanisms retain the original
evaluation scripts rather than forcing them into this scalar-threshold adapter.
"""
import argparse
from pathlib import Path

import numpy as np

from .config import ROOT, load_config, read_json, write_json
from .evaluation import metrics
from .openset_data import load_data
from .provenance import run_provenance, split_digest
from .rejector import calibrate, decide

SPLITS=("val_thr","test_known","test_unknown")


def evaluate(dataset, artifact, root=ROOT, mode="recalibrated"):
    directory = Path(artifact)
    info = read_json(directory/"manifest.json")
    config = load_config(dataset)
    graphs,meta = load_data(dataset,root)
    expected = dict(dataset=config["dataset"],classes=meta["classes"],
                    fit_fingerprint=meta["fit_fingerprint"],
                    split_digests={n:split_digest(graphs[n]) for n in SPLITS})
    if any(info.get(k)!=v for k,v in expected.items()):
        raise ValueError("Baseline artifact does not match the prepared splits")
    if (info.get("score_direction")!="higher_is_unknown" or not info.get("method")
            or not info.get("training_config") or "seed" not in info):
        raise ValueError("Method, seed, score direction and original training configuration required")
    scores,pred = {},{}
    for n in SPLITS:
        g = graphs[n]
        with np.load(directory/f"{n}.npz",allow_pickle=False) as a:
            if not np.array_equal(a["row_id"],g["row_id"].numpy()):
                raise ValueError(f"Row order mismatch: {n}")
            scores[n],pred[n] = a["score"],a["prediction"]
        if (scores[n].shape != (len(g["y"]),) or not np.isfinite(scores[n]).all()
                or pred[n].shape != scores[n].shape or not np.isin(pred[n],np.arange(meta["K"])).all()):
            raise ValueError(f"Invalid baseline score or prediction: {n}")
    K,benign = meta["K"],meta["benign_id"]
    if mode == "recalibrated":
        threshold = calibrate(scores["val_thr"],graphs["val_thr"]["y"].numpy(),
                              K,benign,config["rejection"]["frr"])
    elif mode == "original":
        if "original_tau" not in info or not np.isfinite(info["original_tau"]) or not info.get("original_tau_source"):
            raise ValueError("Original threshold value and source required")
        tau = float(info["original_tau"])
        threshold = dict(tau=tau,by_class=np.full(K,tau),fallback_classes=[],rule="global")
    else:
        raise ValueError("Unknown calibration mode")
    result = metrics(scores["test_known"],scores["test_unknown"],pred["test_known"],pred["test_unknown"],
                     graphs["test_known"]["y"].numpy(),threshold,meta)
    result.update(calibration_mode=mode,manifest=info,
                  calibration_frr=float((decide(scores["val_thr"],pred["val_thr"],threshold,K)==K).mean()))
    result["provenance"] = run_provenance(meta,graphs,info["seed"],config["rejection"],method=info["method"],
                                          calibration_mode=mode,threshold=threshold,
                                          calibration_source="val_thr" if mode=="recalibrated" else
                                          info["original_tau_source"])
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True)
    p.add_argument("--artifact",type=Path,required=True)
    p.add_argument("--mode",choices=["original","recalibrated"],required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--root",type=Path,default=ROOT)
    a=p.parse_args()
    write_json(a.output,evaluate(a.dataset,a.artifact,a.root,a.mode))
