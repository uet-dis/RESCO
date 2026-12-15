"""Machine-readable evaluation provenance, not proof of historical pre-registration."""
import hashlib
import platform
import subprocess

import numpy as np
import torch

from .config import ROOT


def array_digest(values):
    a = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(f"{a.dtype}:{a.shape}".encode())
    digest.update(memoryview(a).cast("B"))
    return digest.hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_digest(graph):
    digest = hashlib.sha256()
    for key in ("row_id","edge_index","edge_attr","y","y_unknown_id"):
        a = graph[key].cpu().contiguous().numpy()
        digest.update(f"{key}:{a.dtype}:{a.shape}".encode())
        digest.update(memoryview(a).cast("B"))
    return digest.hexdigest()


def code_environment():
    # Source commit, uncommitted tracked changes, and library versions of the running code.
    try:
        commit = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
        dirty = bool(subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],
                                             cwd=ROOT,text=True).strip())
    except (OSError,subprocess.CalledProcessError):
        commit,dirty = None,None
    import faiss
    import sklearn
    import pandas
    return dict(commit=commit,dirty=dirty,
                environment=dict(python=platform.python_version(),torch=str(torch.__version__),
                                 numpy=np.__version__,pandas=pandas.__version__,
                                 sklearn=sklearn.__version__,faiss=getattr(faiss,"__version__","unknown")))


def data_provenance(metadata, graphs, names=("val_thr","test_known","test_unknown")):
    # Fit data, preparation settings, and the rows/features of the loaded calibration and test splits.
    return dict(preparation_config=metadata.get("preparation_config"),fit_fingerprint=metadata["fit_fingerprint"],
                split_digests={n:split_digest(graphs[n]) for n in names if n in graphs})


def run_provenance(metadata, graphs, seed, settings, names=("val_thr","test_known","test_unknown"), **extra):
    # Common record of non-evaluation runs (comparison, analysis, benchmark, classifier and artifact checks).
    return dict(code_environment(),**data_provenance(metadata,graphs,names),seed=seed,effective_settings=settings,
                **extra)


def evaluation_manifest(state):
    from .classifier import encoder_fingerprint
    return dict(code_environment(),config=state["config"],
                encoder_fingerprint=encoder_fingerprint(state["checkpoint"]),
                head_digest={name:array_digest(t.cpu().numpy()) for name,t in sorted(state["head"].state_dict().items())},
                **data_provenance(state["metadata"],state["graphs"]))
