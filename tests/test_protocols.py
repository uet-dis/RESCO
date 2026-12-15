import unittest
import numpy as np
import pandas as pd

from resco.protocols import grouped_split, temporal_split
from resco.openset_data import build_graphs, fit_scaler, host_split, validation_halves, validate_host_parts, drop_conflicts, multilabel_rows, check_support
from resco.verify import validate


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        n=200
        self.raw=pd.DataFrame(dict(IPV4_SRC_ADDR=["a"]*n, IPV4_DST_ADDR=["b"]*n,
             Attack=np.repeat(["Benign","A","U"],[90,90,20]), row_id=np.arange(n),
             x=np.arange(n,dtype=float), Timestamp=pd.date_range("2020-01-01",periods=n,freq="min").astype(str)))
        self.cfg=dict(dataset="toy",data=dict(held_out=["U"],timestamp_dayfirst=False),
                      split=dict(train=.8,validation=.1,test=.1,selection_share=.5,seed=42))

    def test_conflict_filter_training_only(self):
        raw=self.raw.iloc[:5].copy()
        raw["Attack"]=["A","A","Benign","A","A"]
        raw["x"]=[1.,1.,1.,2.,2.]
        retained=drop_conflicts(raw)
        self.assertEqual(retained.row_id.tolist(),[3,4])
        self.assertEqual(len(multilabel_rows(raw.iloc[:0])),0)
        # A conflicting record elsewhere cannot change a fixed training subset.
        train=raw.iloc[[0,1,3,4]].copy()
        np.testing.assert_array_equal(drop_conflicts(train).row_id,train.row_id)
        self.assertEqual(len(drop_conflicts(train)),4)

    def test_grouped(self):
        # Held-out duplicate must move known counterpart to test as well.
        self.raw.loc[180,"x"]=self.raw.loc[0,"x"]
        self.raw.loc[1,"x"]=self.raw.loc[2,"x"]
        parts=grouped_split(self.raw,self.cfg,["x"])
        self.assertIn(0,parts["test_known"].row_id.values)
        for a in ("train","val_sel","val_thr","test_known"):
            for b in ("train","val_sel","val_thr","test_known","test_unknown"):
                if a!=b and set((a,b))!={"test_known","test_unknown"}:
                    self.assertFalse(set(parts[a].x)&set(parts[b].x))
        graphs,meta=build_graphs(parts,fit_scaler(parts["train"],["x"]),["x"],[-10.,10.])
        self.assertEqual(validate(graphs,meta)["test_unknown"]["n"],20)
        graphs["val_thr"]["row_id"][0]=graphs["train"]["row_id"][0]
        with self.assertRaises(ValueError):
            validate(graphs,meta)

    def test_temporal(self):
        parts=temporal_split(self.raw,self.cfg)
        for c in ("Benign","A"):
            times=[pd.to_datetime(parts[p].loc[parts[p].Attack==c,"Timestamp"]) for p in ("train","val_sel","val_thr","test_known")]
            self.assertTrue(all(a.max()<b.min() for a,b in zip(times,times[1:])))

    def test_temporal_twelve_hour_clock(self):
        # CICIDS2017 style: "4/7/2017 1:00" is 13:00 (no AM/PM); afternoon flows must follow the morning ones.
        morning=[f"4/7/2017 {9+i//60}:{i%60:02d}" for i in range(100)]
        afternoon=[f"4/7/2017 {1+i//60}:{i%60:02d}" for i in range(100)]
        raw=pd.DataFrame(dict(IPV4_SRC_ADDR=["a"]*220,IPV4_DST_ADDR=["b"]*220,
             Attack=["Benign"]*100+["A"]*100+["U"]*20,row_id=np.arange(220),x=np.arange(220,dtype=float),
             Timestamp=[morning[i//2] if i%2==0 else afternoon[i//2] for i in range(200)]+morning[:20]))
        cfg=dict(self.cfg,data=dict(held_out=["U"],timestamp_dayfirst=True,timestamp_afternoon_below=8))
        parts=temporal_split(raw,cfg)
        for c in ("Benign","A"):
            train=parts["train"].loc[parts["train"].Attack==c,"Timestamp"]
            test=parts["test_known"].loc[parts["test_known"].Attack==c,"Timestamp"]
            self.assertEqual(int(train.isin(morning).sum()),50)
            self.assertTrue(test.isin(afternoon).all())
        bad=raw.copy(); bad.loc[0,"Timestamp"]="4/7/2017 7:00"
        with self.assertRaises(ValueError):
            temporal_split(bad,cfg)

    def test_temporal_missing_selection_class(self):
        # A 12-row tie straddles the 85% boundary and goes wholly to calibration.
        times = pd.date_range("2020-01-01", periods=100, freq="min").astype(str).tolist()
        a = times[:80] + [times[80]]*12 + times[92:]
        raw = pd.DataFrame(dict(IPV4_SRC_ADDR=["a"]*220, IPV4_DST_ADDR=["b"]*220,
                                Attack=["Benign"]*100+["A"]*100+["U"]*20,
                                row_id=np.arange(220), x=np.arange(220,dtype=float),
                                Timestamp=times+a+times[:20]))
        cfg = dict(self.cfg, data=dict(held_out=["U"], protocol="temporal", timestamp_dayfirst=False,
                                      selection_present_only=True))
        parts = temporal_split(raw,cfg)
        self.assertNotIn("A", parts["val_sel"].Attack.values)
        self.assertIn("A", parts["val_thr"].Attack.values)
        graphs, meta = build_graphs(parts,fit_scaler(parts["train"],["x"]),["x"],[-10.,10.])
        meta["selection_present_only"] = True
        validate(graphs,meta)
        cfg["data"]["selection_present_only"] = False
        with self.assertRaises(ValueError):
            temporal_split(raw,cfg)

    def test_host_manifest_and_support(self):
        hosts = [f"h{i:03}" for i in range(100)]
        rows = [(h,h,c,j) for h in hosts for c in ("Benign","A","B","U") for j in range(30)]
        raw = pd.DataFrame(rows,columns=["IPV4_SRC_ADDR","IPV4_DST_ADDR","Attack","x"])
        raw["x"] = np.arange(len(raw))
        raw["row_id"] = np.arange(len(raw))
        cfg = dict(self.cfg, data=dict(held_out=["U"],host_seed=42))
        first, manifest = host_split(raw,cfg,return_manifest=True)
        parts = validation_halves(first,cfg)
        validate_host_parts(parts,manifest,raw,cfg)
        self.assertEqual(sum(manifest["host_counts"]),100)
        self.assertEqual(set(parts["test_unknown"].Attack),{"U"})
        self.assertTrue(set(parts["val_sel"].row_id).isdisjoint(parts["val_thr"].row_id))

    def test_support_rules(self):
        def part(counts):
            labels = [c for c, n in counts.items() for _ in range(n)]
            return pd.DataFrame(dict(Attack=labels))
        known, held = {"Benign", "A", "B"}, {"U"}
        ok = dict(train=part(dict(Benign=50, A=50, B=50)), val_sel=part(dict(Benign=10, A=10, B=10)),
                  val_thr=part(dict(Benign=10, A=10, B=10)), test_known=part(dict(Benign=10, A=10, B=10)),
                  test_unknown=part(dict(U=100)))
        check_support(ok, known, held, "toy")
        bad = [dict(ok, val_thr=part(dict(Benign=10, A=9, B=10))),          # a known class below 10
               dict(ok, test_unknown=part(dict(U=99))),                       # fewer than 100 unknown flows
               dict(ok, test_known=part(dict(Benign=10, A=10, B=10, U=1))),   # held-out label in a known part
               dict(ok, test_unknown=part(dict(U=100, A=1)))]                 # known label in the unknown part
        for parts in bad:
            with self.assertRaises(ValueError):
                check_support(parts, known, held, "toy")
        with self.assertRaisesRegex(ValueError, "two known attack"):
            check_support(ok, {"Benign", "A"}, held, "toy")

    def test_raw_sources_csv_zip_and_fingerprint(self):
        import hashlib, tempfile, zipfile
        from pathlib import Path
        from resco.config import load_config
        from resco.openset_data import fit_fingerprint, raw_sources
        name = "NF-UNSW-NB15-v2"
        csv_name = load_config(name)["data"]["csv"][0]
        with tempfile.TemporaryDirectory() as d:
            raw = Path(d) / "data" / "raw"
            raw.mkdir(parents=True)
            self.assertEqual(raw_sources(name, d), [])
            with zipfile.ZipFile(raw / "release.zip", "w") as z:
                z.writestr(f"folder/{csv_name}", "a,b\n1,2\n")
            (got,) = raw_sources(name, d)
            self.assertEqual(got["file"], "release.zip")
            self.assertEqual(got["sha256"], hashlib.sha256((raw / "release.zip").read_bytes()).hexdigest())
            (raw / csv_name).write_text("a,b\n1,2\n")              # an extracted CSV is read before any zip
            self.assertEqual(raw_sources(name, d)[0]["file"], csv_name)
        known = self.raw[self.raw.Attack != "U"]
        parts = validation_halves(dict(train=known.iloc[0::2], val=known.iloc[1::4], test_known=known.iloc[3::4],
                                       test_unknown=self.raw[self.raw.Attack == "U"]), self.cfg)
        graphs, meta = build_graphs(parts, fit_scaler(parts["train"], ["x"]), ["x"], [-10., 10.])
        before = fit_fingerprint(graphs, meta)
        meta["raw_sources"] = [dict(file="x.zip", bytes=1, sha256="0")]
        self.assertEqual(fit_fingerprint(graphs, meta), before)

    def test_prepare_partition_support(self):
        import tempfile
        from unittest import mock
        from resco.config import read_json
        from resco.openset_data import data_folder, prepare
        rng = np.random.default_rng(0)

        def toy(n_fuzzers):
            counts = dict(Benign=400, DoS=400, Fuzzers=n_fuzzers, Analysis=60, Exploits=60, Worms=60)
            labels = np.repeat(list(counts), list(counts.values()))
            n = len(labels)
            return pd.DataFrame(dict(IPV4_SRC_ADDR=rng.choice(["a", "b", "c"], n), IPV4_DST_ADDR=rng.choice(["d", "e"], n),
                                     Attack=labels, x=rng.normal(size=n), y=rng.normal(size=n), row_id=np.arange(n)))
        source = [dict(file="toy.zip", bytes=1, sha256="0")]
        with tempfile.TemporaryDirectory() as d, mock.patch("resco.openset_data.raw_sources", return_value=source):
            with mock.patch("resco.openset_data.load_raw", return_value=toy(400)):
                prepare("NF-UNSW-NB15-v2/P1", d)
            self.assertEqual(read_json(data_folder("NF-UNSW-NB15-v2/P1", d) / "dataset.json")["raw_sources"], source)
            with mock.patch("resco.openset_data.load_raw", return_value=toy(60)):
                with self.assertRaisesRegex(ValueError, "infeasible partition"):
                    prepare("NF-UNSW-NB15-v2/P1", d, force=True)

if __name__=="__main__":
    unittest.main()
