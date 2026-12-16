"""Frozen third-party encoders whose outputs are INPUTS of perm-1-mono (they are not part of the released weights):

  CheMeleon  (MIT, Zenodo 15460715)               2048-d molecule embedding + per-atom states (2048-d)
  Uni-Mol v1 (MIT, dptech/Uni-Mol-Models)          512-d CLS embedding
  MoLFormer-XL-both-10pct (Apache-2.0, IBM)        per-atom states from layers 8 and 12 (2 x 768)

Weights are downloaded from the official sources on first use (pinned revisions / checksums in configs/featurizer.json via models.yaml).
Copied from the reference implementation; the lookup cache of precomputed training-set embeddings is NOT used.
"""
import contextlib, hashlib, json, os, tempfile, urllib.request
from pathlib import Path
import numpy as np
import torch
from rdkit import Chem
from .molecular_graph import AM, ATOM_RE
from ..utils.validation import can_write


def _cache_choice():
    """-> (directory, None) or (None, message). PERM_CACHE if set (it must be usable), else $XDG_CACHE_HOME/perm, else ~/.cache/perm, else, when the
    home directory is missing or read-only (containers, some clusters), a per-user directory under the temporary directory."""
    explicit = os.environ.get("PERM_CACHE")
    if explicit:
        d = Path(explicit)
        return (d, None) if can_write(d) and not d.is_file() else (None, f"PERM_CACHE={d} is not a writable directory")
    home = os.path.expanduser("~")   # "~" itself when the account has no home directory
    base = Path(os.environ["XDG_CACHE_HOME"]) if os.environ.get("XDG_CACHE_HOME") else (Path(home) / ".cache" if home != "~" else None)
    candidates = ([base / "perm"] if base else []) + [Path(tempfile.gettempdir()) / f"perm-cache-{os.getuid() if hasattr(os, 'getuid') else 'user'}"]
    usable = [d for d in candidates if can_write(d) and not d.is_file()]
    return (usable[0], None) if usable else (None, "no writable cache directory: set PERM_CACHE")


def cache_problem():
    """Message if there is no usable cache directory (see cache_dir), else None."""
    return _cache_choice()[1]


def cache_dir():
    """Writable cache directory (CheMeleon weights, library logs); created on first use. ValueError if there is none: check cache_problem() first."""
    d, problem = _cache_choice()
    if problem:
        raise ValueError(problem)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _import_unimol():
    """unimol_tools creates ./logs in the current directory while it is imported. Import it from the PERM cache directory, so that a read-only or
    unrelated working directory neither makes the import fail nor gets a logs/ folder."""
    with contextlib.chdir(cache_dir()):
        from unimol_tools import UniMolRepr
    return UniMolRepr


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ensure_chemeleon(spec):
    p = cache_dir() / "chemeleon_mp.pt"
    if not p.exists() or _md5(p) != spec["md5"]:
        tmp = p.with_suffix(".part"); urllib.request.urlretrieve(spec["url"], tmp)
        if _md5(tmp) != spec["md5"]:
            tmp.unlink(); raise RuntimeError("CheMeleon checksum mismatch")
        tmp.replace(p)
    return p


class ExternalEncoders:
    def __init__(self, featurizer_cfg, fm_norm):
        self.cfg = featurizer_cfg["external_encoders"]; self.fm_mu = np.asarray(fm_norm["mu"], np.float32); self.fm_sd = np.asarray(fm_norm["sd"], np.float32); self.fm_clip = float(fm_norm["clip"])
        self._mp = None; self._molformer = None; self._unimol = None

    # -- CheMeleon message passing (shared by the molecule- and the atom-level path; same weights)
    def _chemeleon(self):
        if self._mp is None:
            from chemprop import featurizers
            from chemprop.nn import BondMessagePassing
            ck = torch.load(ensure_chemeleon(self.cfg["chemeleon"]), weights_only=True, map_location="cpu")
            mp = BondMessagePassing(**ck["hyper_parameters"]); mp.load_state_dict(ck["state_dict"]); mp.eval()
            self._mp = (mp, featurizers.SimpleMoleculeMolGraphFeaturizer())
        return self._mp

    @torch.no_grad()
    def _chemeleon_molecule(self, smis, bs=128):
        from chemprop.data import BatchMolGraph
        from chemprop.models import MPNN
        from chemprop.nn import MeanAggregation, RegressionFFN
        mp, fz = self._chemeleon(); model = MPNN(message_passing=mp, agg=MeanAggregation(), predictor=RegressionFFN(input_dim=mp.output_dim)).eval()
        out = np.full((len(smis), 2048), np.nan, np.float32)
        for i in range(0, len(smis), bs):
            idx, gs = [], []
            for j, s in enumerate(smis[i:i + bs]):
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    idx.append(i + j); gs.append(fz(m))
            if not gs:
                continue
            b = BatchMolGraph(gs); b.to("cpu"); out[idx] = model.fingerprint(b).cpu().numpy()
        return out

    def _unimol_repr(self, smis):
        if self._unimol is None:
            UniMolRepr = _import_unimol()
            self._unimol = UniMolRepr(data_type="molecule", remove_hs=False, model_name=self.cfg["unimol"]["model_name"], use_cuda=False, use_gpu=False)  # use_cuda defaults to True in unimol_tools: force CPU even where CUDA is visible
        return np.asarray(self._unimol.get_repr(list(smis), return_atomic_reprs=False), np.float32)

    def fm_features(self, smiles):
        """[N, 2560] standardised (clip +-8): CheMeleon molecule embedding | Uni-Mol v1 CLS embedding."""
        S = list(smiles); ok = [i for i, s in enumerate(S) if Chem.MolFromSmiles(s) is not None]; out = np.full((len(S), 2560), np.nan, np.float32)
        out[:, :2048] = self._chemeleon_molecule(S); out[ok, 2048:] = self._unimol_repr([S[i] for i in ok])
        return np.clip((out - self.fm_mu) / self.fm_sd, -self.fm_clip, self.fm_clip).astype(np.float32)

    @torch.no_grad()
    def atom_encodings(self, smiles):
        """[N, 64, 3584]: MoLFormer-XL layers 8|12 (1536) | CheMeleon atom states (2048), main fragment, SMILES-token -> atom alignment."""
        from chemprop.data import BatchMolGraph
        frag = [max(s.split("."), key=len) for s in smiles]; N = len(frag)
        if self._molformer is None:
            from transformers import AutoModel, AutoTokenizer
            c = self.cfg["molformer"]
            tok = AutoTokenizer.from_pretrained(c["repo"], revision=c["revision"], trust_remote_code=True)
            enc = AutoModel.from_pretrained(c["repo"], revision=c["revision"], trust_remote_code=True, deterministic_eval=True).eval().to("cpu")
            self._molformer = (tok, enc)
        tok, enc = self._molformer
        ae_mol = np.zeros((N, AM, 1536), np.float32)
        for i in range(0, N, 128):
            b = tok(frag[i:i + 128], padding=True, return_tensors="pt")
            hs = enc(input_ids=b["input_ids"], attention_mask=b["attention_mask"], output_hidden_states=True).hidden_states
            h = torch.stack([hs[8], hs[12]], 2).reshape(len(frag[i:i + 128]), -1, 1536).float().cpu().numpy()
            for r, smi in enumerate(frag[i:i + 128]):
                ts = tok.convert_ids_to_tokens(b["input_ids"][r][b["attention_mask"][r].bool()])
                pos = [t for t, s in enumerate(ts) if ATOM_RE.match(s)]; na = Chem.MolFromSmiles(smi).GetNumAtoms()
                if len(pos) == na:
                    ae_mol[i + r, :min(na, AM)] = h[r, pos[:AM]]
        mp, ft = self._chemeleon(); mols = [Chem.MolFromSmiles(s) for s in frag]; ae_ch = np.zeros((N, AM, 2048), np.float32)
        for i in range(0, N, 256):
            ch = mols[i:i + 256]; h = mp(BatchMolGraph([ft(m) for m in ch])).float().numpy(); sizes = [m.GetNumAtoms() for m in ch]; off = 0
            for r, sz in enumerate(sizes):
                ae_ch[i + r, :min(sz, AM)] = h[off:off + sz][:AM]; off += sz
        return np.concatenate([ae_mol, ae_ch], axis=-1)
