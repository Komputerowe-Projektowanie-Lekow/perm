"""Loading perm-1-mono: safetensors weights (no pickle) + JSON configs; SHA-256 verification; pinned download from Hugging Face."""
import hashlib, json
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_FILE = "checkpoints/perm-1-mono.safetensors"


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_manifest(path=None):
    import yaml
    return yaml.safe_load(Path(path or ROOT / "configs" / "models.yaml").read_text())


REQUIRED_FILES = (WEIGHTS_FILE, "model_index.json", *(f"configs/{n}.json" for n in ("architecture", "normalization", "calibration", "gate", "featurizer")))
_VERIFIED = set()   # (file, size, mtime, pinned hash) of weights whose SHA-256 has been checked in this process


def weights_location(weights_dir=None, manifest=None):
    """Directory that holds (or will hold) the weights: the explicit path, else checkpoints/perm-1-mono-<version>/ inside the repository."""
    manifest = manifest or load_manifest()
    return Path(weights_dir) if weights_dir else ROOT / "checkpoints" / f"perm-1-mono-{manifest['model_version']}"


def fetch_weights(d, manifest=None):
    """Download the pinned revision (configs/models.yaml) of the weights, configs and model index into `d`. Needs the network; errors are not intercepted."""
    from huggingface_hub import snapshot_download
    w = (manifest or load_manifest())["weights"]
    snapshot_download(repo_id=w["repo"], revision=w["revision"], local_dir=str(d), allow_patterns=["checkpoints/*", "configs/*", "model_index.json"])


def weights_problem(d, manifest=None):
    """Message if the directory `d` is not a complete perm-1-mono release or its weights do not match the pinned SHA-256, else None.
    The hash is also checked for an explicit directory: the CLI reports it in <output>.meta.json."""
    manifest = manifest or load_manifest(); d = Path(d)
    missing = [n for n in REQUIRED_FILES if not (d / n).is_file()]
    if missing:
        return f"{d}: not a perm-1-mono directory, missing {', '.join(missing)}"
    try:
        has_sets = "s3_sets90" in json.loads((d / "configs/calibration.json").read_text())
    except ValueError:
        return f"{d}: configs/calibration.json is not valid JSON"
    if not has_sets:   # a weights directory downloaded for release 1.0 is not refreshed automatically
        return (f"{d}: configs/calibration.json has no 's3_sets90' block (weights directory of an older release); delete the directory so that the pinned "
                f"revision is downloaded again, or pass --weights-dir with the files of release 1.1.0")
    f = d / WEIGHTS_FILE; expected = manifest["weights"].get("sha256"); st = f.stat(); key = (str(f), st.st_size, st.st_mtime_ns, expected)
    if expected and key not in _VERIFIED:
        got = sha256_file(f)
        if got != expected:
            return f"SHA-256 mismatch for {f}: {got} != {expected} (pinned in configs/models.yaml)"
        _VERIFIED.add(key)
    return None


def build_model(arch, state):
    """FlagshipReasoningPairformer from architecture.json + state dict (same construction as the reference loader, CPU)."""
    from ..model.architecture import FlagshipReasoningPairformer
    from ..model.layers import Trans, SwiGLU
    a = arch; NF = a.get("n_atom_features", 38)
    if "auxw" in state:
        aux_dim = state["auxw"].shape[0]; uq = state["aux_slot_ids"].tolist(); aux_slots = [uq[i] for i in state["aux_ix"].tolist()]
    elif "auxh.1.weight" in state:
        aux_dim = state["auxh.1.weight"].shape[0]; aux_slots = None
    else:
        aux_dim = 0; aux_slots = None
    enc = tuple([1536] * a.get("pf_enc", 0) + [2048] * a.get("pf_encc", 0))
    opts = dict(cache_kv=a.get("pf_cache_kv", True), unc=a.get("pf_unc", 0), grid_fix=a.get("grid_fix", 1), grid_mask=a.get("grid_mask", 1), avail=a.get("avail_mask", 0), prof_off=a.get("prof_off", 1), aux=aux_dim, aux_slots=aux_slots)
    loop_opts = dict(loop_norm=a.get("loop_norm", 1), km_loop=a.get("km_loop", 0), sc_prof=a.get("sc_prof", 1), sc_pair=a.get("sc_pair", 1), coupled_R=a.get("coupled_R", 1), af_recycles=a.get("af_recycles", 6), rec_ens=a.get("rec_ens", 1), esm_gate=a.get("esm_gate", 1))
    fnd_opts = dict(qk_norm=a.get("qk_norm", 1), drop_path=a.get("drop_path", 0.0), untie_dec=a.get("untie_dec", 0), ssl_atom=0, ssl_lat=0, ssl_pair=0, ssl_mid=0, readout_btl=a.get("readout_btl", 256), mdcg_head=0, rec_ens_min=a.get("rec_ens_min", 1))
    fnd_opts["injection_mode"] = a.get("injection_mode", "base")
    fnd_opts.update({k: a.get(k, 0) for k in ("s3_v2", "s3_detach", "aen_fdrop", "pair_skip_last", "eval_match")})
    m = FlagshipReasoningPairformer(NF, a["pf_d"], a["pf_cz"], a["pf_heads"], a["pf_blocks"], a["pf_recycles"], a["pf_mloops"], a["pf_mblocks"], a["drop"], None, ct=(a.get("pf_ct", 0) or None), slot_drop=a["slot_drop"], enc=enc, opts=opts, loop_opts=loop_opts, fnd_opts=fnd_opts)
    if a.get("pf_swiglu", False):
        for mlp in (x for x in m.modules() if isinstance(x, Trans)):
            mlp.fused = SwiGLU.apply
    r = m.load_state_dict(state, strict=False)
    assert not r.unexpected_keys and all(k.startswith("enc.") for k in r.missing_keys), (r.unexpected_keys, r.missing_keys)
    m.use_fm = bool(a.get("fm", 0)); m.use_wide = bool(a.get("wide", 0)); m.md_extra = bool(a.get("md_extra", 0)); m.fm_extra = bool(a.get("fm_extra", 0))
    return m.eval()


def load_perm(weights_dir):
    """-> dict(model, poff, arch, norm, calibration, gate, featurizer, index)"""
    d = Path(weights_dir); cfg = lambda n: json.loads((d / "configs" / f"{n}.json").read_text())
    arch, norm = cfg("architecture"), cfg("normalization")
    tensors = load_file(str(d / WEIGHTS_FILE), device="cpu")
    state = {k[len("state."):]: v for k, v in tensors.items() if k.startswith("state.")}
    poff = {}
    for key, blocks in norm["poff_stats_b"].items():
        c, g = (int(x) for x in key.split("."))
        poff[(c, g)] = dict(beta=tensors[f"poff.{c}.{g}.beta"].numpy(), xm=tensors[f"poff.{c}.{g}.xm"].numpy(), ym=tensors[f"poff.{c}.{g}.ym"].numpy(), base=tensors[f"poff.{c}.{g}.base"].numpy(),
                            stats_b=[(np.asarray(m_), np.asarray(s_), float(sc_)) for m_, s_, sc_ in blocks])
    return dict(model=build_model(arch, state), poff=poff, arch=arch, norm=norm, calibration=cfg("calibration"), gate=cfg("gate"), featurizer=cfg("featurizer"), index=json.loads((d / "model_index.json").read_text()))
