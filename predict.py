#!/usr/bin/env python
"""PERM v1.1 CLI (CPU).  python predict.py --smiles "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC"
                         python predict.py --input examples/molecules.csv --output results/predictions.csv --num-threads 8"""
import argparse, json, sys, time
from pathlib import Path


def _positive_int(x):
    v = int(x)
    if v < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description="PERM v1.1 (perm-1-mono): inner-membrane permeability and retention for E. coli, CPU inference")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--smiles", help="single SMILES"); g.add_argument("--input", help="CSV with a 'smiles' column (optional 'id')")
    ap.add_argument("--output", help="output CSV (default: print to stdout)")
    ap.add_argument("--device", default="cpu", help="only 'cpu' is supported")
    ap.add_argument("--num-threads", type=_positive_int, default=None, help="CPU threads (default: min(8, available CPUs))")
    ap.add_argument("--weights-dir", default=None, help="local directory with checkpoints/ and configs/ (default: pinned download, see configs/models.yaml)")
    ap.add_argument("--keep-out-of-scope", action="store_true", help="also return raw values for acids/zwitterions (outside the validated domain; flagged by status)")
    args = ap.parse_args(argv)
    import pandas as pd
    from src import MODEL_VERSION
    from src.utils.validation import output_problem, parse_input
    table, problem = (parse_input(args.input) if args.input else (None, None))   # everything that can be checked is checked before the slow model load
    problem = problem or (output_problem(args.output) if args.output else None)
    if problem:
        sys.exit(f"error: {problem}")
    from src.inference import PermPredictor
    t0 = time.perf_counter()
    problem = PermPredictor.startup_problem(args.weights_dir, args.device)   # unsupported --device, no cache directory, missing weights, SHA-256 mismatch
    if problem:
        sys.exit(f"error: {problem}")
    P = PermPredictor(args.weights_dir, args.device, args.num_threads)
    if args.smiles:
        D = P.predict([args.smiles], keep_out_of_scope=args.keep_out_of_scope)
    else:
        D = P.predict(table["smiles"].tolist(), ids=table["id"].tolist() if "id" in table else None, keep_out_of_scope=args.keep_out_of_scope)
    meta = {"model_version": MODEL_VERSION, "weights_sha256": P.weights_sha256, "n": len(D), "status_counts": D["status"].value_counts().to_dict(), "seconds": round(time.perf_counter() - t0, 2), "threads": P.threads}
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True); D.to_csv(args.output, index=False, float_format="%.6g")
        Path(args.output + ".meta.json").write_text(json.dumps(meta, indent=1)); print(json.dumps(meta), file=sys.stderr); print(f"-> {args.output}", file=sys.stderr)
    else:
        with pd.option_context("display.max_columns", None, "display.width", 250):
            print(D.T.to_string(header=False) if len(D) == 1 else D.to_string(index=False))
        print(json.dumps(meta), file=sys.stderr)


if __name__ == "__main__":
    main()
