"""Contract tests for what fitting may read, which external artifacts are refused, and how prepared splits are
validated. Synthetic data only; these tests check software behavior, not benchmark results."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

import main as cli
from resco.analysis import analyze_seed, select_analysis, summarize_analysis
from resco.baseline_artifacts import evaluate as evaluate_artifact
from resco.classifier import classifier_path, fit_classifier
from resco.classifier_comparison import EXTERNAL, run as compare_classifiers
from resco.compare import direct_profiles, route_threshold
from resco.config import load_config, read_json, write_json
from resco.encoder import Encoder, leave_one_out_mean, training_profiles
from resco.evaluation import evaluate_seed
from resco.openset_data import build_graphs, data_folder, fit_scaler, load_data, load_fit_data, save_data
from resco.provenance import split_digest
from resco.rejector import calibrate
from resco.training import model_path, train_seed
from resco.verify import validate

DATASET = "NF-UNSW-NB15-v2"
TEMPORAL = "CICIDS2017/temporal"          # its configuration allows a known class to be absent from E_sel


def toy_parts(seed=42, sel_benign_only=False):
    rng = np.random.default_rng(seed)
    row = 0

    def part(n, unknown=False, labels=None):
        nonlocal row
        if labels is None:
            labels = np.full(n, "U") if unknown else np.where(np.arange(n) % 2, "A", "Benign")
        x = rng.normal(0, .2, (n, 2)) + np.where(labels == "U", 3., np.where(labels == "A", 1., 0.))[:, None]
        ids = np.arange(row, row + n)
        row += n
        return pd.DataFrame(dict(IPV4_SRC_ADDR=np.where(ids % 5 == 0, "c", "a"),
                                 IPV4_DST_ADDR=np.where(ids % 3 == 0, "a", "b"),
                                 Attack=labels, row_id=ids, x=x[:, 0], y=x[:, 1]))

    sel_labels = np.full(40, "Benign") if sel_benign_only else None
    parts = dict(train=part(200), val_sel=part(40, labels=sel_labels), val_thr=part(40), test_known=part(40),
                 test_unknown=part(20, True))
    parts["test_unknown"]["IPV4_SRC_ADDR"] = "new"
    return parts


def prepared(root, dataset=DATASET, parts=None):
    # The prepared form that resco.openset_data.prepare writes, including the recorded preparation settings.
    parts = parts or toy_parts()
    features = ["x", "y"]
    graphs, meta = build_graphs(parts, fit_scaler(parts["train"], features), features, [-10., 10.])
    config = load_config(dataset)
    meta["preparation_config"] = {k: config[k] for k in ("data", "split")}
    meta["selection_present_only"] = bool(config["data"].get("selection_present_only", False))
    save_data(dataset, graphs, meta, root)
    return graphs, meta


def train(root, force=False):
    train_seed(DATASET, "resco", 1, root, epochs=2, patience=1, force=force, device="cpu")
    fit_classifier(DATASET, "resco", 1, root, "cpu", force=force)


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.mkdtemp()
        cls.root = Path(cls.tmp)
        prepared(cls.root)
        train(cls.root)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_cli_train_reads_no_test_or_calibration_tensors(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prepared(root)
            for name in ("val_thr", "test_known", "test_unknown"):
                (data_folder(DATASET, root) / f"{name}.pt").unlink()
            argv = ["main.py", "train", "--dataset", DATASET, "--seeds", "1", "--epochs", "2", "--patience", "1",
                    "--device", "cpu", "--root", str(root)]
            with mock.patch.object(sys, "argv", argv):
                cli.main()
            self.assertTrue(model_path(DATASET, "resco", 1, root).exists())
            self.assertTrue(classifier_path(DATASET, "resco", 1, root).exists())

    def test_changed_test_tensors_change_neither_fit_nor_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prepared(root)
            fingerprint = load_fit_data(DATASET, root)[1]["fit_fingerprint"]
            train(root)
            first = evaluate_seed(DATASET, "resco", 1, root)
            weights = torch.load(model_path(DATASET, "resco", 1, root), weights_only=True)
            folder = data_folder(DATASET, root)
            for name in ("test_known", "test_unknown"):
                graph = torch.load(folder / f"{name}.pt", weights_only=True)
                graph["edge_attr"] = torch.flip(graph["edge_attr"], [0]).clamp(-10., 10.) + .5
                if name == "test_known":
                    graph["y"] = 1 - graph["y"]                       # two known classes: labels swapped
                torch.save(graph, folder / f"{name}.pt")
            self.assertEqual(load_fit_data(DATASET, root)[1]["fit_fingerprint"], fingerprint)
            train(root, force=True)
            again = torch.load(model_path(DATASET, "resco", 1, root), weights_only=True)
            for part in ("encoder", "head"):
                for key, value in weights[part].items():
                    self.assertTrue(torch.equal(value, again[part][key]), f"{part}.{key} changed")
            second = evaluate_seed(DATASET, "resco", 1, root)
            self.assertEqual(second["tau"], first["tau"])
            self.assertEqual(second["calibration_frr"], first["calibration_frr"])
            self.assertNotEqual(second["provenance"]["split_digests"]["test_known"],
                                first["provenance"]["split_digests"]["test_known"])

    def test_per_class_and_route_thresholds_fall_back_below_100(self):
        rng = np.random.default_rng(0)
        labels = np.r_[np.zeros(300, int), np.ones(50, int)]
        scores = rng.random(350)
        threshold = calibrate(scores, labels, 2, 0, .1, "per_class", predictions=labels)
        self.assertEqual(threshold["fallback_classes"], [1])
        self.assertAlmostEqual(threshold["by_class"][1], threshold["tau"])
        self.assertAlmostEqual(threshold["by_class"][0], float(np.quantile(scores[:300], .9)))
        mask = np.zeros(350, bool)
        mask[:99] = True
        tau, pooled = route_threshold(scores, mask, .1)
        self.assertTrue(pooled)
        self.assertAlmostEqual(tau, float(np.quantile(scores, .9)))
        mask[99] = True
        tau, pooled = route_threshold(scores, mask, .1)
        self.assertFalse(pooled)
        self.assertAlmostEqual(tau, float(np.quantile(scores[:100], .9)))

    def test_roles_self_loop_and_direct_feature_order(self):
        # flows 0->1, 0->0 (self-loop), 1->0, 2->0
        edge = torch.tensor([[0, 0, 1, 2], [1, 0, 0, 0]])
        x = torch.tensor([[1., 0.], [2., 0.], [3., 0.], [4., 0.]])
        graph = dict(edge_index=edge, edge_attr=x, y=torch.zeros(4, dtype=torch.long), num_nodes=4)
        (mean_in, mean_out), (degree_in, degree_out) = training_profiles(graph)
        torch.testing.assert_close(mean_out[0], x[[0, 1]].mean(0))
        torch.testing.assert_close(mean_in[0], x[[1, 2, 3]].mean(0))
        # the self-loop leaves each directional profile of node 0 once
        torch.testing.assert_close(leave_one_out_mean(mean_out, degree_out, edge[0, 1:2], x[1:2])[0], x[0])
        torch.testing.assert_close(leave_one_out_mean(mean_in, degree_in, edge[1, 1:2], x[1:2])[0], x[[2, 3]].mean(0))
        # the encoder reads the source's outgoing and the destination's incoming profile; swapped roles differ
        encoder = Encoder(2, "resco", {"embedding_dim": 4}).eval()
        with torch.no_grad():
            z = encoder(mean_in, mean_out, edge, x, (degree_in, degree_out), False)
            manual = encoder.fc_edge(torch.cat([encoder.relu(encoder.fc_out(mean_out[edge[0]])), x,
                                                encoder.relu(encoder.fc_in(mean_in[edge[1]]))], 1))
            swapped = encoder(mean_in, mean_out, edge.flip(0), x, (degree_in, degree_out), False)
        torch.testing.assert_close(z, manual)
        self.assertFalse(torch.allclose(z[0], swapped[0]))
        # direct-profile control: [P_out(source), x, P_in(destination)], in this order
        direct = direct_profiles(graph, ((mean_in, mean_out), (degree_in, degree_out)), 2)
        np.testing.assert_allclose(direct[0], np.r_[mean_out[0].numpy(), x[0].numpy(), mean_in[1].numpy()])

    def test_selection_artifacts_refused_when_unverified(self):
        root = self.root
        graphs, meta = load_fit_data(DATASET, root)
        base = compare_classifiers(DATASET, 1, root, "cpu")
        self.assertEqual(base["missing_downstream"], list(EXTERNAL))
        folder = root / "selection_artifacts"
        folder.mkdir()
        sel = graphs["val_sel"]
        info = dict(dataset=DATASET, seed=1, fit_fingerprint=meta["fit_fingerprint"],
                    encoder_fingerprint=base["encoder_fingerprint"], selection_digest=base["selection_digest"],
                    classes=meta["classes"], classifier="LightGBM", training_config={"toy": True})
        rows, truth = sel["row_id"].numpy(), sel["y"].numpy()
        write_json(folder / "LightGBM.json", info)
        np.savez(folder / "LightGBM.npz", row_id=rows, prediction=truth)
        accepted = compare_classifiers(DATASET, 1, root, "cpu", folder)
        self.assertEqual([r["macro_f1"] for r in accepted["downstream"] if r["name"] == "LightGBM"], [1.0])
        self.assertNotIn("LightGBM", accepted["missing_downstream"])
        np.savez(folder / "LightGBM.npz", row_id=rows[::-1], prediction=truth[::-1])          # row order
        with self.assertRaisesRegex(ValueError, "row order"):
            compare_classifiers(DATASET, 1, root, "cpu", folder)
        np.savez(folder / "LightGBM.npz", row_id=rows, prediction=np.full(len(rows), meta["K"]))  # not a class
        with self.assertRaisesRegex(ValueError, "Invalid candidate"):
            compare_classifiers(DATASET, 1, root, "cpu", folder)
        np.savez(folder / "LightGBM.npz", row_id=rows, prediction=truth)
        write_json(folder / "LightGBM.json", dict(info, fit_fingerprint="other data"))
        with self.assertRaisesRegex(ValueError, "Unverified"):
            compare_classifiers(DATASET, 1, root, "cpu", folder)
        shutil.rmtree(folder)

    def test_baseline_artifact_refused_on_row_order(self):
        root = self.root
        graphs, meta = load_data(DATASET, root)
        folder = root / "baseline_artifact"
        folder.mkdir()
        names = ("val_thr", "test_known", "test_unknown")
        write_json(folder / "manifest.json",
                   dict(dataset=DATASET, classes=meta["classes"], fit_fingerprint=meta["fit_fingerprint"],
                        split_digests={n: split_digest(graphs[n]) for n in names}, method="synthetic_scalar",
                        seed=1, score_direction="higher_is_unknown", training_config={"toy": True}))
        for name in names:
            g = graphs[name]
            np.savez(folder / f"{name}.npz", row_id=g["row_id"].numpy(), score=np.linspace(0., 1., len(g["y"])),
                     prediction=np.zeros(len(g["y"]), dtype=int))
        self.assertEqual(evaluate_artifact(DATASET, folder, root, "recalibrated")["calibration_mode"], "recalibrated")
        g = graphs["test_known"]
        np.savez(folder / "test_known.npz", row_id=g["row_id"].numpy()[::-1],
                 score=np.linspace(0., 1., len(g["y"])), prediction=np.zeros(len(g["y"]), dtype=int))
        with self.assertRaisesRegex(ValueError, "Row order"):
            evaluate_artifact(DATASET, folder, root, "recalibrated")
        shutil.rmtree(folder)

    def test_analysis_small_grid_matches_evaluation(self):
        root = self.root
        real = load_config

        def small(name):
            config = real(name)
            config["analysis"] = dict(k_values=[1, 2], frr_values=[config["rejection"]["frr"], .1],
                                      bank_sizes=[50, config["rejection"]["bank_size"]],
                                      threshold_rules=["global", "per_class"])
            return config

        with mock.patch("resco.evaluation.load_config", side_effect=small):
            tables = analyze_seed(DATASET, "resco", 1, root)
        sweep, logits = tables["sweep"], tables["logit_rejectors"]
        self.assertEqual(len(sweep), 2 * 2 * 2 * 2)                # banks x k x alpha x rules
        self.assertEqual(len(logits), 2 * 2 * 2)                   # MSP/energy x alpha x rules
        self.assertEqual(sorted(sweep.bank_actual.unique().tolist()), [50, 200])
        reference = evaluate_seed(DATASET, "resco", 1, root)
        config = load_config(DATASET)
        point = sweep[(sweep.bank_requested == config["rejection"]["bank_size"]) & (sweep.k == 1)
                      & (sweep.frr_nominal == config["rejection"]["frr"]) & (sweep.tau_mode == "global")]
        self.assertEqual(len(point), 1)
        self.assertAlmostEqual(point.tau.iloc[0], reference["tau"], places=6)
        self.assertAlmostEqual(point.kp1_all.iloc[0], reference["kp1_all"], places=6)
        self.assertAlmostEqual(point.unk_recall.iloc[0], reference["unk_recall"], places=6)
        records = select_analysis(sweep, logits, small(DATASET))
        self.assertEqual(set(records["sensitivity"].panel), {"neighbors", "rejection_target", "bank"})

    def test_analysis_provenance_and_summary_guards(self):
        # Each analysed seed records its fit/split digests; a summary refuses duplicate seeds or mixed splits.
        root = self.root
        real = load_config

        def small(name):
            config = real(name)
            config["analysis"] = dict(k_values=[1], frr_values=[config["rejection"]["frr"]], bank_sizes=[50],
                                      threshold_rules=["global"])
            return config

        with mock.patch("resco.evaluation.load_config", side_effect=small):
            tables = analyze_seed(DATASET, "resco", 1, root)
        folder = root / "outputs" / DATASET / "resco" / "analysis"
        record = read_json(folder / "seed_1" / "provenance.json")
        graphs, meta = load_data(DATASET, root)
        self.assertEqual(record["fit_fingerprint"], meta["fit_fingerprint"])
        self.assertEqual(record["split_digests"], {n: split_digest(graphs[n])
                                                   for n in ("val_thr", "test_known", "test_unknown")})
        self.assertEqual(set(record["bank_row_digests"]), {"50"})
        self.assertIn("environment", record)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            summarize_analysis(DATASET, "resco", [tables, tables], root)
        other = {name: frame.assign(seed=2) for name, frame in tables.items()}
        write_json(folder / "seed_2" / "provenance.json", dict(record, split_digests={}))
        with self.assertRaisesRegex(ValueError, "different splits"):
            summarize_analysis(DATASET, "resco", [tables, other], root)

    def test_prepared_split_row_ids_and_class_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            graphs, meta = prepared(root)
            validate(graphs, meta)
            load_data(DATASET, root)
            folder = data_folder(DATASET, root)
            original = torch.load(folder / "test_known.pt", weights_only=True)
            cases = {"Duplicate row IDs": lambda g: g["row_id"].__setitem__(1, int(g["row_id"][0])),
                     "shared between": lambda g: g["row_id"].__setitem__(0, int(graphs["train"]["row_id"][0])),
                     "coverage": lambda g: g["y"].fill_(0)}
            for message, change in cases.items():
                broken = {k: v.clone() if torch.is_tensor(v) else v for k, v in original.items()}
                change(broken)
                torch.save(broken, folder / "test_known.pt")
                with self.assertRaisesRegex(ValueError, message):
                    load_data(DATASET, root)
                with self.assertRaises(ValueError):
                    validate(dict(graphs, test_known=broken), meta)
            torch.save(original, folder / "test_known.pt")
            load_data(DATASET, root)
        # E_sel without a known class: refused, except under the temporal selection policy of the configuration
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prepared(root, DATASET, toy_parts(sel_benign_only=True))
            with self.assertRaisesRegex(ValueError, "coverage"):
                load_fit_data(DATASET, root)
            graphs, meta = prepared(root, TEMPORAL, toy_parts(sel_benign_only=True))
            load_fit_data(TEMPORAL, root)
            validate(graphs, meta)

    def test_configuration_drift_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prepared(root)
            path = data_folder(DATASET, root) / "dataset.json"
            meta = read_json(path)
            load_fit_data(DATASET, root)
            changed = dict(meta, preparation_config=dict(meta["preparation_config"],
                                                         split=dict(meta["preparation_config"]["split"], seed=7)))
            write_json(path, changed)
            with self.assertRaisesRegex(ValueError, "differ from configuration"):
                load_fit_data(DATASET, root)
            write_json(path, dict(meta, selection_present_only=True))
            with self.assertRaisesRegex(ValueError, "Selection policy changed"):
                load_fit_data(DATASET, root)
            write_json(path, meta)
            load_fit_data(DATASET, root)


if __name__ == "__main__":
    unittest.main()
