#!/usr/bin/env python
"""CPU throughput and memory of PERM v1.0.

Each thread count is measured in a fresh process (so peak RSS is meaningful). Reported per setting: molecules/s end-to-end, seconds per molecule, the split
between RDKit features + conformers, frozen encoders (CheMeleon / Uni-Mol / MoLFormer) and the network, and peak RSS.
The first call is a warm-up and excluded.   python benchmarks/throughput.py --input examples/molecules.csv --threads 1 8 --repeats 3 --output benchmarks/throughput.json"""
import argparse, json, platform, resource, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def single(a):
    sys.path.insert(0, str(ROOT))
    import pandas as pd
    from src.inference import PermPredictor
    df = pd.read_csv(a.input); sm = df["smiles"].tolist()
    t0 = time.perf_counter(); P = PermPredictor(a.weights_dir, "cpu", a.single); t_load = time.perf_counter() - t0
    P.predict(sm[:min(4, len(sm))])  # warm-up (lazy imports, allocator)
    P.timing.clear(); runs = []
    for _ in range(a.repeats):
        t = time.perf_counter(); D = P.predict(sm); runs.append(time.perf_counter() - t)
    n_ok = int((D["status"] == "ok").sum()); best = min(runs); tm = {k: v / a.repeats for k, v in P.timing.items()}
    print(json.dumps({"threads": a.single, "n_input": len(sm), "n_ok": n_ok, "load_s": round(t_load, 1), "seconds_best": round(best, 2), "seconds_runs": [round(r, 2) for r in runs],
                      "mol_per_s": round(n_ok / best, 3), "s_per_mol": round(best / n_ok, 3), "stage_s_per_run": {k: round(v, 2) for k, v in tm.items()},
                      "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)}))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", required=True); ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 8]); ap.add_argument("--repeats", type=int, default=3); ap.add_argument("--output")
    ap.add_argument("--single", type=int, help=argparse.SUPPRESS); a = ap.parse_args()
    if a.single:
        return single(a)
    res = []
    for t in a.threads:
        cmd = [sys.executable, __file__, "--input", a.input, "--repeats", str(a.repeats), "--single", str(t)] + (["--weights-dir", a.weights_dir] if a.weights_dir else [])
        r = subprocess.run(cmd, capture_output=True, text=True, env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": ""})
        line = [l for l in r.stdout.splitlines() if l.startswith("{")]
        if r.returncode or not line:
            sys.exit(f"threads={t} failed:\n{r.stderr[-1500:]}")
        res.append(json.loads(line[-1])); print(line[-1], flush=True)
    import torch, rdkit
    meta = {"cpu": next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor()), "logical_cpus": __import__("os").cpu_count(),
            "torch": torch.__version__, "rdkit": rdkit.__version__, "python": platform.python_version(), "date": time.strftime("%Y-%m-%d"), "note": "wall-clock, effort 1/4, fp32; machine load during the run is not controlled"}
    if a.output:
        Path(a.output).write_text(json.dumps({"meta": meta, "results": res}, indent=1)); print("->", a.output)


if __name__ == "__main__":
    main()
