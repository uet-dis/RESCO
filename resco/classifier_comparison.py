"""Selection-only comparison of the training head and downstream classifiers.

MLP head and ET are evaluated directly. Other downstream models require their
original E_sel prediction artifacts; do not guess missing architectures or
training parameters. No test tensors are loaded.
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from .classifier import classify, classifier_path, encoder_fingerprint, load_classifier
from .config import ROOT, default_device, load_config, read_json, write_json
from .encoder import embed, head_logits, training_profiles
from .openset_data import load_fit_data
from .provenance import file_digest, run_provenance, split_digest
from .training import load_model

EXTERNAL = ("DNN","CNN","XGBoost","LightGBM","CatBoost")


def run(dataset, seed=1, root=ROOT, device=None, artifacts=None):
    device = device or default_device()
    config = load_config(dataset)
    graphs, meta = load_fit_data(dataset,root)
    encoder,head,checkpoint = load_model(dataset,"resco",seed,meta,root,device)
    context = training_profiles(graphs["train"],device)
    sel = graphs["val_sel"]
    batch = config["training"]["batch_size"]
    z = embed(encoder,sel,context,batch,device)
    fingerprint = encoder_fingerprint(checkpoint)
    forest = load_classifier(classifier_path(dataset,"resco",seed,root),fingerprint)
    y = sel["y"].numpy()
    K = meta["K"]
    labels = np.unique(y).tolist() if config["data"].get("selection_present_only",False) else list(range(K))
    digest = split_digest(sel)
    def score(pred):
        pred = np.asarray(pred)
        if pred.shape != y.shape or not np.isin(pred,np.arange(K)).all():
            raise ValueError("Invalid candidate class predictions")
        return float(f1_score(y,pred,labels=labels,average="macro",zero_division=0))
    result = dict(dataset=config["dataset"],seed=seed,fit_fingerprint=meta["fit_fingerprint"],
                  encoder_fingerprint=fingerprint,selection_digest=digest,classes=meta["classes"],
                  selection_labels=labels,selection_rows=len(y),
                  training_head=dict(name="MLP training head",
                    macro_f1=score(head_logits(head,z,batch,device).argmax(1))),
                  downstream=[dict(name="ET",macro_f1=score(classify(forest,z)),source="fitted ET")],
                  missing_downstream=list(EXTERNAL))
    if artifacts is not None:
        directory = Path(artifacts)
        for name in EXTERNAL:
            manifest = directory/f"{name}.json"
            path = directory/f"{name}.npz"
            if not manifest.exists() and not path.exists():
                continue
            info = read_json(manifest)
            expected = dict(dataset=config["dataset"],seed=seed,fit_fingerprint=meta["fit_fingerprint"],
                            encoder_fingerprint=fingerprint,selection_digest=digest,classes=meta["classes"],
                            classifier=name)
            if any(info.get(k)!=v for k,v in expected.items()) or not info.get("training_config"):
                raise ValueError(f"Unverified selection artifact: {name}")
            with np.load(path,allow_pickle=False) as a:
                if not np.array_equal(a["row_id"],sel["row_id"].numpy()):
                    raise ValueError(f"Selection row order mismatch: {name}")
                value = score(a["prediction"])
            result["downstream"].append(dict(name=name,macro_f1=value,source="imported selection artifact",
                                             training_config=info["training_config"]))
            result["missing_downstream"].remove(name)
    result["provenance"] = run_provenance(meta, graphs, seed, dict(selection_labels=labels), names=("val_sel",),
                                          encoder_fingerprint=fingerprint,
                                          classifier_sha256=file_digest(classifier_path(dataset,"resco",seed,root)))
    path = Path(root)/"outputs"/config["dataset"]/"resco"/"classifier_comparison"/f"seed_{seed}.json"
    write_json(path,result)
    print(path)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--device",default=None)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--artifacts",type=Path)
    a=p.parse_args()
    run(a.dataset,a.seed,a.root,a.device,a.artifacts)
