"""Prepared-flow benchmark and numerical invariance audit of frozen inference.

Timings exclude feature extraction, scaling, and raw-IP lookup. Report separately
from raw-to-label latency; do not compare these timings as identical workloads.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .config import ROOT, default_device, load_config, write_json
from .classifier import classify
from .encoder import training_profiles
from .inference import FrozenRESCO, FrozenDirectionalEncoder
from .theory import cache_payload_bytes, cache_break_even
from .openset_data import load_data
from .rejector import knn_distance
from .training import load_model
from .provenance import run_provenance


def quantiles(values):
    return dict(mean_ms=float(np.mean(values)*1000),p50_ms=float(np.quantile(values,.5)*1000),
                p99_ms=float(np.quantile(values,.99)*1000))


def benchmark(dataset, seed, root=ROOT, device=None, n=1000, batch_size=256, repeats=20):
    device = device or default_device()
    config = load_config(dataset)
    graphs, meta = load_data(dataset, root)
    state = FrozenRESCO.from_dataset(dataset,seed,root,device)
    # Stratified test probe (known/unknown); no tuning or threshold updates.
    rng = np.random.default_rng(seed)
    rows=[]
    for name in ("test_known","test_unknown"):
        g=graphs[name]
        idx=rng.choice(len(g["y"]),min(n,len(g["y"])),replace=False)
        rows.append((g["edge_index"][:,idx],g["edge_attr"][idx]))
    edge=torch.cat([a for a,_ in rows],1).numpy()
    x=torch.cat([v for _,v in rows]).numpy()
    N=len(x)
    order=rng.permutation(N)
    def predict(ids):
        return state.predict_preprocessed(edge[0,ids],edge[1,ids],x[ids])
    def batch(ids):
        values=[predict(ids[i:i+batch_size]) for i in range(0,len(ids),batch_size)]
        return tuple(np.concatenate([a[j] for a in values]) for j in (0,1))
    for _ in range(3):
        predict(order[:min(batch_size,N)])
    start=time.perf_counter()
    pred,score=batch(np.arange(N))
    batch_seconds=time.perf_counter()-start
    pp,ss=batch(order)
    inv=np.argsort(order)
    single_labels=[]; single_scores=[]; latency=[]
    for i in range(N):
        start=time.perf_counter()
        a,b=predict(np.array([i]))
        latency.append(time.perf_counter()-start)
        single_labels.append(a[0]); single_scores.append(b[0])
    err=np.abs(score-np.asarray(single_scores))
    flips=pred!=np.asarray(single_labels)
    # Isolate cache arithmetic: compare both encoders with the same fixed bank and threshold.
    net, _, _ = load_model(dataset, "resco", seed, meta, root, device)
    context = training_profiles(graphs["train"], device)
    emb_error, score_error, cache_flips, reject_flips = [], [], [], []
    with torch.no_grad():
        for start in range(0,N,batch_size):
            sl = slice(start,start+batch_size)
            e = torch.as_tensor(edge[:,sl],device=device)
            v = torch.as_tensor(x[sl],device=device)
            full = net(*context[0], e, v, context[1], False).cpu().numpy()
            cached = state.cache.encode(e[0],e[1],v).cpu().numpy()
            a = knn_distance(state.bank,full,(state.k,))[:,0]
            b = knn_distance(state.bank,cached,(state.k,))[:,0]
            y1 = np.where(a>state.tau,len(state.classes),classify(state.classifier,full))
            y2 = np.where(b>state.tau,len(state.classes),classify(state.classifier,cached))
            emb_error.extend(np.max(np.abs(full-cached),axis=1))
            score_error.extend(np.abs(a-b))
            cache_flips.extend(y1!=y2)
            reject_flips.extend((a>state.tau)!=(b>state.tau))
    batch_probe=order[:min(batch_size,N)]
    # Compare identical prepared batches; synchronize CUDA for encoder-only timings.
    def sync():
        if str(device).startswith("cuda"):
            torch.cuda.synchronize(device)
    probe_e = torch.as_tensor(edge[:,batch_probe], device=device)
    probe_x = torch.as_tensor(x[batch_probe], device=device)
    def timed(call):
        sync()
        start = time.perf_counter()
        result = call()
        sync()
        return time.perf_counter()-start, result
    build, cache = timed(lambda: FrozenDirectionalEncoder(net, context))
    def full_encode():
        return net(*context[0], probe_e, probe_x, context[1], False)
    def cached_encode():
        return cache.encode(probe_e[0], probe_e[1], probe_x)
    with torch.no_grad():
        full_encode(); cached_encode()
        uncached = float(np.mean([timed(full_encode)[0] for _ in range(repeats)]))/len(batch_probe)
        cached_cost = float(np.mean([timed(cached_encode)[0] for _ in range(repeats)]))/len(batch_probe)
    payload = cache_payload_bytes(len(meta["node_map"]), net.fc_edge.out_features, cache.src.element_size())
    times=[]
    for _ in range(repeats):
        start=time.perf_counter()
        predict(batch_probe)
        times.append(time.perf_counter()-start)
    result=dict(dataset=config["dataset"],seed=seed,device=str(device),fit_fingerprint=meta["fit_fingerprint"],
                n=N,batch_size=len(batch_probe),scope="scaled features and integer endpoints to labels",
                tau=state.tau,single=quantiles(latency),batch=quantiles(times),
                encoder_only=dict(cache_build_seconds=build, uncached_seconds_per_flow=uncached,
                                  cached_seconds_per_flow=cached_cost, cache_role_payload_bytes=payload,
                                  batch_size=len(batch_probe),
                                  break_even_flows=cache_break_even(build,uncached,cached_cost)),
                batch_flows_per_second=float(len(batch_probe)/np.mean(times)),
                full_batch_flows_per_second=float(N/batch_seconds),
                single_batch_label_agreement=float((~flips).mean()),single_batch_max_score_error=float(err.max()),
                permuted_label_agreement=float((pred==pp[inv]).mean()),
                permuted_max_score_error=float(np.max(np.abs(score-ss[inv]))),
                flips=int(flips.sum()),flips_near_threshold=int((flips & (np.abs(score-state.tau)<=err+1e-8)).sum()),
                cached_uncached_max_embedding_error=float(np.max(emb_error)),
                cached_uncached_max_score_error=float(np.max(score_error)),
                cached_uncached_label_agreement=float(1-np.mean(cache_flips)),
                cached_uncached_rejection_flips=int(np.sum(reject_flips)))
    result["provenance"]=run_provenance(meta,graphs,seed,config["rejection"],**state.provenance)
    path=Path(root)/"outputs"/config["dataset"]/"resco"/"benchmark"/f"seed_{seed}-{str(device).replace(':','_')}.json"
    write_json(path,result)
    print(path)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--device",default=None)
    p.add_argument("--n",type=int,default=1000)
    p.add_argument("--batch-size",type=int,default=256)
    p.add_argument("--repeats",type=int,default=20)
    p.add_argument("--root",type=Path,default=ROOT)
    a=p.parse_args()
    if min(a.n,a.batch_size,a.repeats)<1:p.error("positive n, batch size and repeats required")
    benchmark(a.dataset,a.seed,a.root,a.device,a.n,a.batch_size,a.repeats)
