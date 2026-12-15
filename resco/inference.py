"""Frozen, query-only inference for the main RESCO encoder (internal name resco)."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .classifier import classify, classifier_path, encoder_fingerprint, load_classifier
from .config import ROOT, default_device, load_config
from .encoder import embed, training_profiles
from .openset_data import apply_scaler, safe_cast, load_fit_data
from .rejector import calibrate, fit_bank, knn_distance, sample_bank
from .training import load_model


class FrozenDirectionalEncoder:
    """Cache projected profile branches, including the learned bias for missing roles."""
    @torch.no_grad()
    def __init__(self, encoder, context):
        if encoder.name != "resco" or encoder.extras or encoder.training:
            raise ValueError("Expected the main mean-profile encoder in eval mode")
        mean_in, mean_out = context[0]
        width = encoder.n_features
        ws, wx, wd = encoder.fc_edge.weight.detach().split(width, dim=1)
        self.wx = wx.contiguous().clone()
        self.bias = encoder.fc_edge.bias.detach().clone()
        self.src = F.linear(encoder.relu(encoder.fc_out(mean_out)), ws).contiguous()
        self.dst = F.linear(encoder.relu(encoder.fc_in(mean_in)), wd).contiguous()

    @torch.no_grad()
    def encode(self, src, dst, x):
        device = self.wx.device
        src = torch.as_tensor(src, dtype=torch.long, device=device)
        dst = torch.as_tensor(dst, dtype=torch.long, device=device)
        x = torch.as_tensor(x, dtype=self.wx.dtype, device=device)
        if src.ndim != 1 or dst.shape != src.shape or x.shape != (len(src), self.wx.shape[1]):
            raise ValueError("Expected aligned source/destination vectors and a feature matrix")
        return self.src[src] + F.linear(x, self.wx, self.bias) + self.dst[dst]


class FrozenRESCO:
    """Frozen in-memory state; no test graph, query-derived fitting or online updates."""
    def __init__(self, cache, metadata, classifier, bank, k, tau):
        self.cache, self.classifier, self.bank = cache, classifier, bank
        self.node_map = dict(metadata["node_map"])
        self.unseen = metadata["unseen_node"]
        self.scaler = {key: np.asarray(val) for key, val in metadata["scaler"].items()}
        self.features = tuple(metadata["features"])
        self.clip = tuple(metadata["clip"])
        self.classes = tuple(metadata["classes"])
        self.k, self.tau = int(k), float(tau)

    @classmethod
    def from_dataset(cls, dataset, seed=1, root=ROOT, device=None, backend=None):
        device = device or default_device()
        config = load_config(dataset)
        graphs, metadata = load_fit_data(dataset, root, include_calibration=True)
        train, cal = graphs["train"], graphs["val_thr"]
        net, _, checkpoint = load_model(dataset, "resco", seed, metadata, root, device)
        context = training_profiles(train, device)
        cache = FrozenDirectionalEncoder(net, context)
        model = load_classifier(classifier_path(dataset, "resco", seed, root), encoder_fingerprint(checkpoint))
        settings = config["rejection"]
        if settings["threshold_rule"] != "global":
            raise ValueError("FrozenRESCO currently supports global calibration only")
        indices = sample_bank(train["y"].numpy(), settings["bank_size"], seed)
        batch = config["training"]["batch_size"]
        bank = fit_bank(embed(net, train, context, batch, device, indices, True),
                        backend or ("cpu" if str(device) == "cpu" else None))
        distances = []
        for start in range(0, len(cal["y"]), batch):
            edge = cal["edge_index"][:, start:start + batch]
            z = cache.encode(edge[0], edge[1], cal["edge_attr"][start:start + batch]).cpu().numpy()
            distances.append(knn_distance(bank, z, (settings["k"],))[:, 0])
        tau = calibrate(np.concatenate(distances), cal["y"].numpy(), metadata["K"],
                        metadata["benign_id"], settings["frr"])["tau"]
        state = cls(cache, metadata, model, bank, settings["k"], tau)
        from .provenance import array_digest, file_digest
        state.provenance = dict(encoder_fingerprint=encoder_fingerprint(checkpoint),
                                classifier_sha256=file_digest(classifier_path(dataset, "resco", seed, root)),
                                bank_row_digest=array_digest(train["row_id"][indices].numpy()),
                                calibration_source="val_thr")
        return state

    def predict_batch(self, srcs, dsts, features):
        src = [self.node_map.get(str(ip), self.unseen) for ip in srcs]
        dst = [self.node_map.get(str(ip), self.unseen) for ip in dsts]
        values = np.asarray(features, dtype=np.float64)
        if not len(src) and not len(dst) and values.size == 0:
            return np.empty(0, np.int64), np.empty(0, np.float64)
        if values.shape != (len(src), len(self.features)) or len(dst) != len(src):
            raise ValueError("Expected one raw feature row per endpoint pair")
        x = apply_scaler(safe_cast(values), self.scaler, self.clip)
        return self.predict_preprocessed(src, dst, x)

    def predict_preprocessed(self, src, dst, x):
        """Internal evaluation path with frozen integer endpoint IDs and scaled features."""
        src, dst, x = np.asarray(src), np.asarray(dst), np.asarray(x)
        if src.ndim != 1 or dst.shape != src.shape or x.shape != (len(src), len(self.features)):
            raise ValueError("Expected aligned prepared inputs")
        if not len(src):
            return np.empty(0, np.int64), np.empty(0, np.float64)
        for ids in (src, dst):
            if ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= self.cache.src.shape[0]).any():
                raise ValueError("Invalid endpoint index")
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite prepared features")
        z = self.cache.encode(src, dst, x).cpu().numpy()
        scores = knn_distance(self.bank, z, (self.k,))[:, 0]
        accepted = scores <= self.tau
        labels = np.full(len(src), len(self.classes), dtype=np.int64)
        if accepted.any():
            labels[accepted] = classify(self.classifier, z[accepted])
        return labels, scores

    def predict_one(self, src, dst, features):
        labels, scores = self.predict_batch([src], [dst], [features])
        return int(labels[0]), float(scores[0])
