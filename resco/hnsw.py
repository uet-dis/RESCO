"""Optional exact-vs-HNSW comparison with explicitly separate calibration modes.

This is a new reproducibility implementation, not a reconstruction of the
historical HNSW experiment. Identical bank rows, normalized vectors, query
embeddings and candidate ET labels are shared by both backends.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import faiss

from .config import ROOT, default_device, write_json
from .encoder import embed
from .evaluation import EVAL_SPLITS, evaluation_state, metrics
from .rejector import fit_bank, normalize, knn_distance, sample_bank, calibrate, decide
from .provenance import evaluation_manifest, array_digest


def build_hnsw(z, links=32, ef_search=64, ef_construction=40):
    if min(links,ef_search,ef_construction) < 1:
        raise ValueError("Positive HNSW settings required")
    vectors = normalize(z)
    index = faiss.IndexHNSWFlat(vectors.shape[1], links, faiss.METRIC_L2)
    index.hnsw.efSearch = ef_search
    index.hnsw.efConstruction = ef_construction
    index.add(vectors)
    return index,None,"hnsw-cpu"


def agreements(exact_scores, approx_scores, predictions, exact_tau, approx_tau, K):
    r1,r2 = exact_scores>exact_tau,approx_scores>approx_tau
    y1,y2 = np.where(r1,K,predictions),np.where(r2,K,predictions)
    return dict(n=len(r1),rejection_agreement=float(np.mean(r1==r2)),
                final_label_agreement=float(np.mean(y1==y2)),
                exact_accept_approx_reject=int((~r1 & r2).sum()),
                exact_reject_approx_accept=int((r1 & ~r2).sum()))


def run(dataset,seed,root=ROOT,device=None,links=32,ef_search=64,ef_construction=40):
    state = evaluation_state(dataset,"resco",seed,root,device or default_device())
    config,meta,graphs = state["config"],state["metadata"],state["graphs"]
    settings = config["rejection"]
    k = settings["k"]
    if settings["threshold_rule"] != "global" or ef_search < k:
        raise ValueError("Global rule and efSearch >= k required")
    train = graphs["train"]
    ids = sample_bank(train["y"].numpy(),settings["bank_size"],seed)
    z = embed(state["encoder"],train,state["context"],config["training"]["batch_size"],
              state["device"],ids,True)
    t = time.perf_counter()
    exact = fit_bank(z,"cpu")
    exact_build = time.perf_counter()-t
    t = time.perf_counter()
    approx = build_hnsw(z,links,ef_search,ef_construction)
    approx_build = time.perf_counter()-t
    del z
    scores,seconds = {},{}
    for name,index in (("exact",exact),("hnsw",approx)):
        scores[name],seconds[name] = {},{}
        for split in EVAL_SPLITS:
            t = time.perf_counter()
            scores[name][split] = knn_distance(index,state["z"][split],(k,))[:,0]
            seconds[name][split] = time.perf_counter()-t
    y_cal = graphs["val_thr"]["y"].numpy()
    K,benign = meta["K"],meta["benign_id"]
    alpha = settings["frr"]
    t_exact = calibrate(scores["exact"]["val_thr"],y_cal,K,benign,alpha)
    t_hnsw = calibrate(scores["hnsw"]["val_thr"],y_cal,K,benign,alpha)
    pred = state["predictions"]
    known_y = graphs["test_known"]["y"].numpy()
    def result(name,threshold):
        s = scores[name]
        m = metrics(s["test_known"],s["test_unknown"],pred["test_known"],pred["test_unknown"],
                    known_y,threshold,meta)
        m["calibration_frr"] = float((decide(s["val_thr"],pred["val_thr"],threshold,K)==K).mean())
        return m
    comparison = {}
    for mode,threshold in (("fixed_exact_threshold",t_exact),("recalibrated_hnsw",t_hnsw)):
        comparison[mode] = dict(metrics=result("hnsw",threshold),agreement={
            n:agreements(scores["exact"][n],scores["hnsw"][n],pred[n],t_exact["tau"],threshold["tau"],K)
            for n in ("test_known","test_unknown")})
    out = dict(dataset=config["dataset"],seed=seed,settings=settings,bank_actual=len(ids),
               links=links,ef_search=ef_search,ef_construction=ef_construction,
               bank_row_digest=array_digest(train["row_id"][ids].numpy()),
               exact_tau=t_exact["tau"], hnsw_tau=t_hnsw["tau"], calibration_source="val_thr",
               scope="CPU search-only on identical normalized vectors; not raw-to-label latency",
               exact=result("exact",t_exact),comparisons=comparison,
               search_seconds=seconds,build_seconds=dict(exact=exact_build,hnsw=approx_build),
               numerical_order_violations={n:int((scores["hnsw"][n]<scores["exact"][n]-1e-5).sum())
                                           for n in EVAL_SPLITS},
               provenance=evaluation_manifest(state))
    path = Path(root)/"outputs"/config["dataset"]/"resco"/"hnsw"/f"seed_{seed}-m{links}-ef{ef_search}-efc{ef_construction}.json"
    write_json(path,out)
    print(path)
    return out


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--device",default=None)
    p.add_argument("--links",type=int,default=32)
    p.add_argument("--ef-search",type=int,default=64)
    p.add_argument("--ef-construction",type=int,default=40)
    p.add_argument("--root",type=Path,default=ROOT)
    a=p.parse_args()
    run(a.dataset,a.seed,a.root,a.device,a.links,a.ef_search,a.ef_construction)
