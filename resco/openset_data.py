# Open-set data: download, raw flows (a per-class sample of the two largest datasets), open-set split (held-out
# classes in the test set only; or the host split; records under more than one label removed from the training part
# only), validation halves, scaling fitted on Benign training flows, and the IP graph. `python main.py download|prepare`.
import json
import hashlib
import re
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from .config import ROOT, dataset_name, load_config, read_json, write_json

UQ_API = "https://api.rdm.uq.edu.au/datasets/{}/download"
NON_FEATURES = {"IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Label", "Attack", "Label_15class", "row_id", "Timestamp"}
SPLITS = ("train", "val_sel", "val_thr", "test_known", "test_unknown")
PARTITION = re.compile(r"P\d+")          # additional held-out settings P1-P5 of the configs


# Download

def fetch(url, target):
    partial = target.with_name(target.name + ".partial")
    try:
        urllib.request.urlretrieve(url, partial)
        partial.replace(target)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def download_dataset(dataset, root=ROOT):
    config = load_config(dataset)
    name, data = config["dataset"], config["data"]
    raw = Path(root) / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if data["uq_id"] is None:
        # The UNB release sits behind a registration form.
        if any(raw.rglob("GeneratedLabelledFlows.zip")) or cicids2017_csvs(raw):
            print(f"{name}: found in data/raw")
            return
        print(f"{name} must be downloaded manually:")
        print(f"  1. Open {data['page']}, fill in the form and download GeneratedLabelledFlows.zip")
        print("     (not MachineLearningCSV.zip, which has no IP columns).")
        print("  2. Put the zip file, unextracted, in data/raw/.")
        return
    target = raw / f"{name}.zip"
    if target.exists() or find_csv(raw, data["csv"]):
        print(f"{name}: found in data/raw")
        return
    with urllib.request.urlopen(UQ_API.format(data["uq_id"]), timeout=60) as response:
        url = json.load(response).get("url")
    if not isinstance(url, str) or not url.startswith("https://"):
        raise RuntimeError(f"UQ did not return a download link; download {name} from {data['page']} "
                           f"into data/raw/")
    print(f"{name}: downloading to data/raw/{target.name}")
    fetch(url, target)
    print(f"{name}: done ({target.stat().st_size / 1e6:.0f} MB)")


# Raw data

def find_csv(raw, names):
    for name in names:
        found = sorted(raw.rglob(name))
        if found:
            return found[0]
    return None


def cicids2017_csvs(raw):
    # Extracted daily files; only the header is read to find the IP columns.
    files = []
    for path in sorted(raw.rglob("*.csv"), key=lambda p: p.name):
        header = pd.read_csv(path, nrows=0, encoding="latin-1").columns
        if "Source IP" in [c.strip() for c in header]:
            files.append(path)
    return files


def read_cicids2017(raw, retain_timestamp=False):
    parts = []
    archives = sorted(raw.rglob("GeneratedLabelledFlows.zip"))
    if archives:
        with zipfile.ZipFile(archives[0]) as archive:
            members = [m for m in archive.namelist() if m.lower().endswith(".csv")]
            for member in sorted(members, key=lambda m: Path(m).name):
                with archive.open(member) as source:
                    parts.append(pd.read_csv(source, encoding="latin-1", low_memory=False))
    else:
        parts = [pd.read_csv(p, encoding="latin-1", low_memory=False) for p in cicids2017_csvs(raw)]
    if not parts:
        raise FileNotFoundError("CICIDS2017: put GeneratedLabelledFlows.zip in data/raw/")
    for part in parts:
        part.columns = [c.strip() for c in part.columns]
    raw = pd.concat(parts, ignore_index=True)
    raw = raw.rename(columns={"Source IP": "IPV4_SRC_ADDR", "Destination IP": "IPV4_DST_ADDR",
                              "Label": "Attack"})
    raw = raw.drop(columns=[c for c in (("Flow ID",) if retain_timestamp else ("Flow ID", "Timestamp")) if c in raw.columns])
    raw = raw[~(raw.IPV4_SRC_ADDR.isna() | raw.IPV4_DST_ADDR.isna())].copy()
    labels = raw.Attack.astype(str).str.replace("\x96", "-", regex=False)
    labels = labels.str.replace(r"\s+", " ", regex=True).str.strip()
    raw["Attack"] = labels.replace({"BENIGN": "Benign"})
    raw["Label"] = (raw.Attack != "Benign").astype(np.int64)
    identifiers = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack", "Label"]
    if retain_timestamp:
        if "Timestamp" not in raw:
            raise ValueError("Temporal protocol requires original CIC timestamps")
        identifiers.append("Timestamp")
    features = [c for c in raw.columns if c not in identifiers]
    raw[features] = raw[features].apply(pd.to_numeric, errors="coerce")
    raw[features] = raw[features].replace([np.inf, -np.inf], np.nan)
    return raw.dropna(subset=features, how="any").copy()[identifiers + features]


def raw_sources(dataset, root=ROOT):
    """SHA-256 of the release files that load_raw reads (recorded in dataset.json, not in the fit fingerprint)."""
    from .provenance import file_digest
    config = load_config(dataset)
    data, raw_dir = config["data"], Path(root) / "data" / "raw"
    if data["reader"] == "cicids2017":
        files = sorted(raw_dir.rglob("GeneratedLabelledFlows.zip"))[:1] or cicids2017_csvs(raw_dir)
    else:
        path = find_csv(raw_dir, data["csv"])
        files = [path] if path else [a for a in sorted(raw_dir.rglob("*.zip"))
                                     if any(Path(m).name in data["csv"] for m in zipfile.ZipFile(a).namelist())][:1]
    return [dict(file=f.name, bytes=f.stat().st_size, sha256=file_digest(f)) for f in files]


def load_raw(dataset, root=ROOT):
    config = load_config(dataset)
    name, data = config["dataset"], config["data"]
    raw_dir = Path(root) / "data" / "raw"
    if data["reader"] == "cicids2017":
        temporal = data.get("protocol") == "temporal"
        interim = Path(root) / "data" / "interim" / ("CICIDS2017-temporal.csv" if temporal else "CICIDS2017.csv")
        if not interim.exists():
            interim.parent.mkdir(parents=True, exist_ok=True)
            # Preserve the paper run's CSV round-trip so float parsing matches its prepared data.
            read_cicids2017(raw_dir, retain_timestamp=temporal).to_csv(interim, index=False, encoding="utf-8")
        raw = pd.read_csv(interim, low_memory=False, encoding="utf-8")
    else:
        def read(source):
            if data["reader"] == "chunked":
                chunks = pd.read_csv(source, chunksize=2_000_000, low_memory=False, encoding="utf-8")
                return pd.concat(list(chunks), ignore_index=True).reset_index(drop=True)
            return pd.read_csv(source, low_memory=False, encoding="utf-8")

        raw = None
        path = find_csv(raw_dir, data["csv"])
        if path:
            raw = read(path)
        else:
            # Read the CSV straight from the downloaded zip, whatever the zip is called.
            for archive_path in sorted(raw_dir.rglob("*.zip")):
                with zipfile.ZipFile(archive_path) as archive:
                    member = next((m for m in archive.namelist() if Path(m).name in data["csv"]), None)
                    if member:
                        with archive.open(member) as source:
                            raw = read(source)
                        break
        if raw is None:
            raise FileNotFoundError(f"{name}: run `python main.py download --dataset {name}` "
                                    f"or put the UQ zip in data/raw/")
    # Row ids index the file order before any filtering; the split files refer to them.
    raw["row_id"] = np.arange(len(raw), dtype=np.int64)
    if data["reader"] == "chunked":
        # Chunked reading exposes repeated header lines and infinite rates; drop both.
        raw = raw[raw.Attack.astype(str).str.strip().str.lower() != "attack"].copy()
        numeric = [c for c in raw.columns if c not in ("Attack", "row_id") and raw[c].dtype != "object"]
        raw[numeric] = raw[numeric].replace([np.inf, -np.inf], np.nan)
        raw = raw.dropna(how="any").copy()
    raw = raw[~raw.Attack.astype(str).isin(data["drop"])].copy()
    if len(raw) != data["rows"]:
        raise ValueError(f"{name}: expected {data['rows']:,} flows after cleaning, got {len(raw):,}; "
                         f"check that data/raw holds the official release")
    if data.get("fraction"):
        raw = sample_classes(raw, data["fraction"], config["split"]["seed"])
        print(f"{name}: kept a {data['fraction']:g} random sample of every class, {len(raw):,} flows")
    return raw


def sample_classes(raw, fraction, seed):
    # The same share of every class, drawn at random inside the class, kept in file order (row ids).
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie in (0, 1)")
    sample = raw.groupby(raw.Attack.astype(str), sort=True).sample(frac=fraction, random_state=seed)
    return sample.sort_values("row_id").copy()


def drop_conflicts(train, name=""):
    # Training records (both addresses and every flow attribute) seen under more than one label inside the training
    # part are removed from it; only training labels are read. Validation and test flows are kept as they are.
    multi = multilabel_rows(train)
    if multi.any():
        print(f"{name}: removed {multi.sum():,} training flows whose record also appears under another training label")
    return train[~multi].copy()


def multilabel_rows(raw):
    # Rows whose record (both addresses and every flow attribute) appears under more than one label; every copy
    # goes. Records are grouped by a 64-bit row hash, and the exact column values confirm each candidate.
    columns = [c for c in raw.columns if c not in ("Label", "Attack", "Label_15class", "row_id", "Timestamp")]
    if raw.empty:
        return np.zeros(0, dtype=bool)
    label = pd.factorize(raw.Attack.astype(str))[0]
    key = np.concatenate([pd.util.hash_pandas_object(raw.iloc[i:i + 2_000_000][columns], index=False).to_numpy()
                          for i in range(0, len(raw), 2_000_000)])
    order = np.argsort(key, kind="stable")
    start = np.r_[0, np.flatnonzero(key[order][1:] != key[order][:-1]) + 1]
    mixed = np.minimum.reduceat(label[order], start) != np.maximum.reduceat(label[order], start)
    candidates = np.sort(order[np.repeat(mixed, np.diff(np.r_[start, len(order)]))])
    record = raw.iloc[candidates][columns].groupby(columns, dropna=False, sort=False).ngroup().to_numpy()
    exact = pd.Series(label[candidates]).groupby(record).transform("nunique").to_numpy() > 1
    out = np.zeros(len(raw), bool)
    out[candidates[exact]] = True
    return out


# Open-set split, scaling and graphs

def feature_columns(raw):
    return [c for c in raw.columns if c not in NON_FEATURES]


def split(raw, config):
    # Held-out classes go to test only; known flows are split train/validation/test, stratified.
    held_out, cfg = config["data"]["held_out"], config["split"]
    missing = set(held_out) - set(raw.Attack.astype(str))
    if missing:
        raise ValueError(f"Held-out classes not found: {sorted(missing)}")
    if "host_seed" in config["data"]:
        return host_split(raw, config)
    is_unknown = raw.Attack.astype(str).isin(held_out)
    known, unknown = raw[~is_unknown].copy(), raw[is_unknown].copy()
    train, rest = train_test_split(known, train_size=cfg["train"], random_state=cfg["seed"],
                                   stratify=known.Attack.astype(str), shuffle=True)
    val, test = train_test_split(rest, train_size=cfg["validation"] / (cfg["validation"] + cfg["test"]),
                                 random_state=cfg["seed"], stratify=rest.Attack.astype(str), shuffle=True)
    train = drop_conflicts(train, config.get("dataset", ""))
    parts = dict(train=train, val=val, test_known=test, test_unknown=unknown)
    return {name: part.reset_index(drop=True) for name, part in parts.items()}


def host_split(raw, config, return_manifest=False):
    # Each host (IP address) goes to train, validation or test with the split's shares; a flow is kept only when
    # both endpoints fall in the same part, and held-out flows only in the test part.
    cfg = config["split"]
    src, dst = raw.IPV4_SRC_ADDR.astype(str).to_numpy(), raw.IPV4_DST_ADDR.astype(str).to_numpy()
    hosts = pd.Index(sorted(pd.unique(np.concatenate([src, dst]))))
    draws = np.random.default_rng(config["data"]["host_seed"]).random(len(hosts))
    part = np.searchsorted(np.cumsum([cfg["train"], cfg["validation"], cfg["test"]]), draws, side="right")
    s, d = part[hosts.get_indexer(src)], part[hosts.get_indexer(dst)]
    held = raw.Attack.astype(str).isin(config["data"]["held_out"]).to_numpy()
    pick = lambda mask: raw[(s == d) & mask].reset_index(drop=True)
    train = pick(~held & (s == 0))
    parts = dict(train=drop_conflicts(train, config.get("dataset", "")).reset_index(drop=True),
                 val=pick(~held & (s == 1)), test_known=pick(~held & (s == 2)), test_unknown=pick(held & (s == 2)))
    if not return_manifest:
        return parts
    manifest = dict(host_seed=config["data"]["host_seed"],
                    host_counts=np.bincount(part, minlength=3).tolist(),
                    host_groups={name: hosts[part == i].tolist()
                                 for i, name in enumerate(("train", "validation", "test"))},
                    cross_group_discarded=int((s != d).sum()),
                    held_out_non_test_discarded=int(((s == d) & held & (s != 2)).sum()),
                    training_conflicts_discarded=len(train)-len(parts["train"]),
                    retained_rows=sum(map(len, parts.values())))
    if sum(manifest[k] for k in ("cross_group_discarded", "held_out_non_test_discarded",
                                 "training_conflicts_discarded", "retained_rows")) != len(raw):
        raise ValueError("Host split accounting mismatch")
    return parts, manifest


def validate_host_parts(parts, manifest, raw, config):
    """Check original host identities before unseen endpoints share a sentinel."""
    groups = {n: set(v) for n, v in manifest["host_groups"].items()}
    if any(groups[a] & groups[b] for a,b in (("train","validation"),("train","test"),("validation","test"))):
        raise ValueError("Overlapping host groups")
    held = set(config["data"]["held_out"])
    if len(set(raw.Attack.astype(str)) - held - {"Benign"}) < 2:
        raise ValueError("Host protocol requires at least two known attack classes")
    for name, rows in parts.items():
        group = "train" if name == "train" else "validation" if name.startswith("val_") else "test"
        endpoints = set(rows.IPV4_SRC_ADDR.astype(str)) | set(rows.IPV4_DST_ADDR.astype(str))
        if not endpoints <= groups[group]:
            raise ValueError(f"Wrong host group: {name}")
    check_support(parts, set(raw.Attack.astype(str)) - held, held, "Infeasible host split")


def check_support(parts, known, held, label):
    """Support rules of the host split and of P1-P5: at least two known attack classes, at least 10 flows of every
    known class in each of train/val_sel/val_thr/test_known, at least 100 held-out test flows, labels in their part."""
    if len(known - {"Benign"}) < 2:
        raise ValueError(f"{label}: at least two known attack classes required")
    for name, rows in parts.items():
        counts = rows.Attack.astype(str).value_counts()
        if name == "test_unknown":
            if len(rows) < 100 or not set(counts.index) <= held:
                raise ValueError(f"{label}: unknown test support/labels")
        elif not set(counts.index) <= known or any(counts.get(c, 0) < 10 for c in known):
            raise ValueError(f"{label}: known-class support in {name}")


def validation_halves(parts, config):
    # E_sel selects the checkpoint, E_thr sets the threshold; both keep the validation order.
    cfg = config["split"]
    index = np.arange(len(parts["val"]), dtype=np.int64)
    sel, thr = train_test_split(index, train_size=cfg["selection_share"], random_state=cfg["seed"],
                                stratify=parts["val"].Attack.astype(str))
    halves = dict(val_sel=parts["val"].iloc[np.sort(sel)], val_thr=parts["val"].iloc[np.sort(thr)])
    out = {name: part for name, part in parts.items() if name != "val"}
    out.update({name: part.reset_index(drop=True) for name, part in halves.items()})
    return out


def safe_cast(values):
    bound = float(np.finfo(np.float32).max) * .5
    x = np.asarray(values, dtype=np.float64)
    x = np.where(np.isfinite(x), np.clip(x, -bound, bound), x)
    return np.nan_to_num(x, nan=0., posinf=bound, neginf=-bound).astype(np.float32)


def fit_scaler(train, features):
    # Min-max scaling fitted on Benign training flows only.
    benign = train.loc[train.Attack.astype(str) == "Benign", features].to_numpy(np.float64)
    if not len(benign):
        raise ValueError("Benign training rows required to fit scaler")
    x = safe_cast(benign)
    low = x.min(0)
    scale = x.max(0) - low
    scale[scale < 1e-12] = 1.
    return dict(min=low.astype(np.float64), range=scale.astype(np.float64))


def apply_scaler(values, scaler, clip):
    x = (np.asarray(values).astype(np.float64) - scaler["min"]) / scaler["range"]
    return np.clip(x, *clip).astype(np.float32)


def build_graphs(parts, scaler, features, clip):
    # Nodes are IP addresses, edges are flows; known labels are sorted, Unknown = K.
    train = parts["train"]
    ips = np.concatenate([train.IPV4_SRC_ADDR.astype(str).values,
                          train.IPV4_DST_ADDR.astype(str).values])
    nodes = {ip: i for i, ip in enumerate(sorted(pd.unique(ips)))}
    unseen = len(nodes)  # reserved zero-profile row, never used by training flows
    classes = sorted(parts["train"].Attack.astype(str).unique().tolist())
    unknown_classes = sorted(parts["test_unknown"].Attack.astype(str).unique().tolist())
    class_id = {c: i for i, c in enumerate(classes)}
    unknown_id = {c: i for i, c in enumerate(unknown_classes)}
    graphs = {}
    for name, part in parts.items():
        src = part.IPV4_SRC_ADDR.astype(str).map(nodes).fillna(unseen).astype(np.int64).values
        dst = part.IPV4_DST_ADDR.astype(str).map(nodes).fillna(unseen).astype(np.int64).values
        labels = part.Attack.astype(str).values
        n = len(part)
        if name == "test_unknown":
            y = np.full(n, len(classes), np.int64)
            y_unknown = np.array([unknown_id[a] for a in labels], np.int64)
        else:
            y = np.array([class_id[a] for a in labels], np.int64)
            y_unknown = np.full(n, -1, np.int64)
        x = apply_scaler(safe_cast(part[features].to_numpy(np.float64)), scaler, clip)
        graphs[name] = dict(edge_index=torch.from_numpy(np.stack([src, dst])),
                            edge_attr=torch.from_numpy(x), y=torch.from_numpy(y),
                            y_unknown_id=torch.from_numpy(y_unknown),
                            row_id=torch.from_numpy(part.row_id.values.astype(np.int64)),
                            num_nodes=len(nodes) + 1)
    metadata = dict(
        classes=classes, unknown_classes=unknown_classes, K=len(classes), F=len(features),
        benign_id=class_id["Benign"], num_nodes=len(nodes) + 1, features=features, scaler=scaler,
        node_map=nodes, unseen_node=unseen, schema_version=2, clip=list(clip),
        split_counts={n: len(p) for n, p in parts.items()},
        class_counts={n: p.Attack.astype(str).value_counts().sort_index().to_dict()
                      for n, p in parts.items()})
    metadata["fit_fingerprint"] = fit_fingerprint(graphs, metadata)
    return graphs, metadata


def fit_fingerprint(graphs, metadata):
    """Bind fitted artifacts to training/selection data, not to test traffic."""
    digest = hashlib.sha256()
    header = {k: metadata[k] for k in ("node_map", "features", "classes", "clip", "schema_version")}
    header["scaler"] = {k: np.asarray(v).tolist() for k, v in metadata["scaler"].items()}
    digest.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode())
    for split_name in ("train", "val_sel"):
        for key in ("edge_index", "edge_attr", "y", "row_id"):
            a = graphs[split_name][key].cpu().contiguous().numpy()
            digest.update(f"{split_name}:{key}:{a.dtype}:{a.shape}".encode())
            digest.update(memoryview(a).cast("B"))
    return digest.hexdigest()


# Prepared data on disk

def data_folder(dataset, root=ROOT):
    return Path(root) / "outputs" / dataset_name(dataset) / "data"


def save_data(dataset, graphs, metadata, root=ROOT):
    folder = data_folder(dataset, root)
    folder.mkdir(parents=True, exist_ok=True)
    for name, graph in graphs.items():
        torch.save(graph, folder / f"{name}.pt")
    np.savez_compressed(folder / "row_ids.npz", **{n: g["row_id"].numpy() for n, g in graphs.items()})
    write_json(folder / "dataset.json", {**metadata, "dataset": dataset_name(dataset)})


def prepare(dataset, root=ROOT, force=False):
    config = load_config(dataset)
    name = config["dataset"]
    if not force and (data_folder(name, root) / "dataset.json").exists():
        print(f"{name}: prepared data already present")
        return load_data(name, root)
    started = time.perf_counter()
    raw = load_raw(name, root)
    features = feature_columns(raw)
    protocol = config["data"].get("protocol", "primary")
    host_manifest = None
    if protocol in ("duplicate", "temporal"):
        from .protocols import grouped_split, temporal_split
        parts = (grouped_split(raw, config, features) if protocol == "duplicate" else temporal_split(raw, config))
    elif protocol == "primary":
        if "host_seed" in config["data"]:
            host_parts, host_manifest = host_split(raw, config, return_manifest=True)
            parts = validation_halves(host_parts, config)
            validate_host_parts(parts, host_manifest, raw, config)
            protocol = "host"
        else:
            parts = validation_halves(split(raw, config), config)
            if PARTITION.fullmatch(name.partition("/")[2]):       # P1-P5 only; the primary setting is not filtered
                held = set(config["data"]["held_out"])
                check_support(parts, set(raw.Attack.astype(str)) - held, held, f"{name}: infeasible partition")
    else:
        raise ValueError(f"Unknown split protocol: {protocol}")
    graphs, metadata = build_graphs(parts, fit_scaler(parts["train"], features), features,
                                    config["split"]["clip"])
    metadata["protocol"] = protocol
    metadata["preparation_config"] = {k: config[k] for k in ("data", "split")}
    metadata["selection_present_only"] = bool(config["data"].get("selection_present_only", False))
    if host_manifest is not None:
        metadata["host_manifest"] = host_manifest
    metadata["raw_rows"] = len(raw)          # flows before the split (after the per-class sample, if any)
    metadata["raw_sources"] = raw_sources(name, root)
    save_data(name, graphs, metadata, root)
    print(f"{name}: prepared {len(raw):,} flows, {metadata['num_nodes']:,} nodes, "
          f"K={metadata['K']}, F={metadata['F']} ({time.perf_counter() - started:.0f} s)")
    return graphs, dict(dataset=name, **metadata)


def load_data(dataset, root=ROOT):
    return load_splits(dataset, root, SPLITS)


def load_fit_data(dataset, root=ROOT, include_calibration=False):
    names = ("train", "val_sel", "val_thr") if include_calibration else ("train", "val_sel")
    return load_splits(dataset, root, names)


def load_splits(dataset, root, names):
    """Read only requested tensors; check row IDs and class coverage; verify the training/selection fingerprint."""
    if not {"train", "val_sel"} <= set(names) or not set(names) <= set(SPLITS):
        raise ValueError("Invalid prepared split selection")
    folder = data_folder(dataset, root)
    if not (folder / "dataset.json").exists():
        raise FileNotFoundError(f"Run `python main.py prepare --dataset {dataset_name(dataset)}` first")
    metadata = read_json(folder / "dataset.json")
    if metadata.get("schema_version") != 2:
        raise ValueError("Legacy prepared data: rerun prepare --force, then train --force")
    config = load_config(dataset)
    expected = {k: config[k] for k in ("data", "split")}
    if "preparation_config" in metadata and metadata["preparation_config"] != expected:
        raise ValueError("Prepared split settings differ from configuration; archive artifacts before preparing again")
    # Older schema-v2 artifacts remain readable, but lack this historical config check.
    expected_policy = bool(config["data"].get("selection_present_only", False))
    if bool(metadata.get("selection_present_only", False)) != expected_policy:
        raise ValueError("Selection policy changed: prepare --force, then train --force")
    graphs = {n: torch.load(folder / f"{n}.pt", map_location="cpu", weights_only=True) for n in names}
    for name, graph in graphs.items():
        n = len(graph["y"])
        if not n:
            raise ValueError(f"Empty prepared split: {name}")
        if graph["edge_index"].shape != (2, n) or graph["edge_attr"].shape != (n, metadata["F"]):
            raise ValueError(f"Prepared tensors have unexpected shapes: {name}")
        edge = graph["edge_index"]
        if (edge < 0).any() or (edge >= metadata["num_nodes"]).any():
            raise ValueError(f"Invalid endpoint IDs: {name}")
        if name == "train" and (edge == metadata["unseen_node"]).any():
            raise ValueError("Training contains unseen sentinel")
        if not torch.isfinite(graph["edge_attr"]).all():
            raise ValueError(f"Nonfinite features: {name}")
        known = (graph["y"] >= 0) & (graph["y"] < metadata["K"])
        if name == "test_unknown" and not bool((graph["y"] == metadata["K"]).all()):
            raise ValueError("test_unknown must carry the Unknown label only")
        if name != "test_unknown" and not bool(known.all()):
            raise ValueError(f"Unknown labels found in {name}")
        ids = graph["row_id"].numpy()
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"Duplicate row IDs: {name}")
        # Every known class in every known split; E_sel may miss one only under the temporal selection policy.
        if name != "test_unknown" and len(torch.unique(graph["y"])) != metadata["K"] \
                and not (name == "val_sel" and expected_policy):
            raise ValueError(f"Known class coverage failure: {name}")
    ids = np.concatenate([graph["row_id"].numpy() for graph in graphs.values()])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Row IDs shared between prepared splits")
    if fit_fingerprint(graphs, metadata) != metadata.get("fit_fingerprint"):
        raise ValueError("Prepared training/selection data do not match the manifest")
    return graphs, metadata
