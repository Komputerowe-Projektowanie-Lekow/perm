"""Shared inference engine of PERM v1 (CLI, tests, benchmark and demo all use it).

SMILES -> standardisation/status -> perm-1-gate (pH 7.4) -> features (RDKit descriptors, Morgan, atom graph, frozen CheMeleon/Uni-Mol/MoLFormer
encoders) -> perm-1-mono (CPU, fp32) -> contract v1.1 table (19 columns: the 16 columns of v1 with pi90 intervals, plus the S3 decision columns).
"""
import time
import numpy as np
import pandas as pd
import torch

from . import MODEL_VERSION
from .calibration import add_pi90, add_s3_sets, s3_sets_config
from .data.batching import build_graph_arrays, chunks, eval_poff
from .data.encoders import ExternalEncoders, cache_problem
from .data.featurizer import DescriptorFeaturizer
from .data.preprocessing import status_of
from .gate import kind as gate_kind, status as gate_status
from .model.heads import decode_outputs
from .model.layers import NG
from .utils.checkpoint import WEIGHTS_FILE, fetch_weights, load_manifest, load_perm, weights_location, weights_problem
from .utils.device import configure_cpu, device_problem
from .utils.validation import read_input

COLUMNS = ["id", "smiles", "status", "ion_kind", "log10P_im_neutral", "pi90_lo_log10P_im_neutral", "pi90_hi_log10P_im_neutral", "log10P_im_cation",
           "pi90_lo_log10P_im_cation", "pi90_hi_log10P_im_cation", "q", "retention_proxy", "ret_tolc", "ret_wt", "n_members", "model_version",
           "q_set90", "ret_tolc_set90", "ret_wt_set90"]
VALUE_COLUMNS = [c for c in COLUMNS if c not in ("id", "smiles", "status", "ion_kind", "n_members", "model_version") and not c.endswith("_set90")]


class PermPredictor:
    @staticmethod
    def startup_problem(weights_dir=None, device="cpu", manifest=None):
        """The first known reason why a predictor cannot be built (a one-line message), or None: unsupported device, no writable cache directory,
        weights directory incomplete or not matching the pinned SHA-256. With the default weights directory empty, the pinned weights are downloaded
        first (needs the network; a network error is not intercepted)."""
        manifest = manifest or load_manifest()
        problem = device_problem(device) or cache_problem()
        if problem:
            return problem
        d = weights_location(weights_dir, manifest)
        if weights_dir is None and not (d / WEIGHTS_FILE).exists():
            fetch_weights(d, manifest)
        return weights_problem(d, manifest)

    def __init__(self, weights_dir=None, device="cpu", num_threads=None, effort="1/4", chunk_size=64, manifest=None):
        """ValueError with the message of startup_problem() if the predictor cannot be built; a command line should call startup_problem() first."""
        manifest = manifest or load_manifest(); problem = self.startup_problem(weights_dir, device, manifest)
        if problem:
            raise ValueError(problem)
        self.threads = configure_cpu(num_threads); self.effort = effort; self.chunk = chunk_size
        self.weights_dir = weights_location(weights_dir, manifest); P = load_perm(self.weights_dir)
        self.model, self.poff, self.norm, self.index, self.calibration = P["model"], P["poff"], P["norm"], P["index"], P["calibration"]
        self.s3_sets = s3_sets_config(self.calibration)
        self.desc = DescriptorFeaturizer(self.norm); self.enc = ExternalEncoders(P["featurizer"], self.norm["fm"])
        self.timing = {}

    @property
    def weights_sha256(self):
        return self.index["sha256"]

    @torch.no_grad()
    def _forward(self, can):
        """raw network read-out for canonical SMILES (all assumed status ok)"""
        t0 = time.perf_counter(); N = len(can); T = torch.tensor
        desc, mor = self.desc(can); GX, GGD, GB, GD3 = build_graph_arrays(can); t1 = time.perf_counter()
        fm = self.enc.fm_features(can); aen = self.enc.atom_encodings(can); t2 = time.perf_counter()
        poff = eval_poff(self.poff, desc, fm, mor, NG); has3 = (T(GD3)[:, 0].sum((1, 2)) > 0).float()
        out = {"im": [], "q": [], "ret": []}; m = self.model
        for sl in chunks(N, 16):
            gr = (T(GX[sl]), T(GGD[sl]), T(GB[sl]), T(GD3[sl]), has3[sl], T(aen[sl]), (poff[0][sl], poff[1][sl]))
            o = m(None, None, T(desc[sl]), T(mor[sl]), T(fm[sl]) if m.use_fm else None, gr, T=1, k=0, reasoning_effort=self.effort)
            for k, v in decode_outputs(o).items():
                out[k].append(v)
        t3 = time.perf_counter()
        for k, v in (("features", t1 - t0), ("encoders", t2 - t1), ("network", t3 - t2)):
            self.timing[k] = self.timing.get(k, 0.0) + v
        return {k: np.concatenate(v) for k, v in out.items()}

    def predict(self, smiles, ids=None, keep_out_of_scope=False):
        """-> DataFrame with the 19 contract columns (v1.1: the 16 of v1 plus q_set90 / ret_tolc_set90 / ret_wt_set90). Out-of-scope rows (acid / zwitterion) get NaN values unless keep_out_of_scope=True; rows with an
        unsupported element, an open-shell species or an unknown second molecule (out_of_scope_element / _radical / _mixture) never get values, the
        network cannot represent those inputs. Every molecule with status ok is processed; an error in the featurisation is raised, not hidden."""
        smiles = list(smiles); n = len(smiles); st = [status_of(s) for s in smiles]
        D = pd.DataFrame({"id": np.arange(n) if ids is None else list(ids), "smiles": smiles, "status": [s for _, s in st]})
        for c in COLUMNS[3:]:
            D[c] = np.nan
        D["ion_kind"] = None; D["n_members"] = 1; D["model_version"] = MODEL_VERSION
        ok = np.array([s == "ok" for _, s in st], bool)
        if not ok.any():
            return D[COLUMNS]
        can = [c for (c, s) in st if s == "ok"]; kinds = [gate_kind(c) for c in can]
        idx = np.flatnonzero(ok); D.loc[idx, "ion_kind"] = kinds; D.loc[idx, "status"] = [gate_status(k) for k in kinds]
        run = np.array([True if keep_out_of_scope else gate_status(k) == "ok" for k in kinds], bool)
        if run.any():
            rc = [c for c, r in zip(can, run) if r]; P = {"im": [], "q": [], "ret": []}
            for sl in chunks(len(rc), self.chunk):
                for k, v in self._forward(rc[sl]).items():
                    P[k].append(v)
            P = {k: np.concatenate(v) for k, v in P.items()}; rows = idx[run]
            D.loc[rows, "log10P_im_neutral"] = P["im"][:, 0]; D.loc[rows, "log10P_im_cation"] = P["im"][:, 1]
            D.loc[rows, "q"] = P["q"]; D.loc[rows, "retention_proxy"] = 1 - P["q"]; D.loc[rows, "ret_tolc"] = P["ret"][:, 0]; D.loc[rows, "ret_wt"] = P["ret"][:, 1]
            add_pi90(D, self.calibration["pi90_halfwidth"]); add_s3_sets(D, self.s3_sets)
        return D[COLUMNS]

    def predict_file(self, path, **kw):
        df = read_input(path); return self.predict(df["smiles"].tolist(), ids=df["id"].tolist() if "id" in df else None, **kw)
