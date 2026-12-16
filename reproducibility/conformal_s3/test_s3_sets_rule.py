"""Tests of the S3 decision rule of contract v1.1 (src.calibration): cut points themselves are `uncertain`, NaN gives no decision (never `uncertain`), the rule equals the
class-conditional conformal set built from t0 / t1, a missing `s3_sets90` block is an error. Needs no research data.
If PERM_WEIGHTS_DIR (a local copy of the weights repository) is set, its configs/calibration.json is also checked against results/s3_sets90.json.
Usage: python reproducibility/conformal_s3/test_s3_sets_rule.py"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; sys.dont_write_bytecode = True; sys.path.insert(0, str(HERE.parents[1]))
from src.calibration import S3_SET_COLUMNS, S3_TASKS, add_s3_sets, s3_set90, s3_sets_config
RES = json.load(open(HERE / 'results/s3_sets90.json'))['tasks']
CFG = {'tasks': {t: {k: RES[t][k] for k in ('t0', 't1', 'low', 'high')} for t in S3_TASKS}}

def test_cut_points():
    for t, c in RES.items():
        assert abs(c['low'] - (1 - c['t1'])) < 1e-12 and c['high'] == c['t0'] and 0 < c['low'] <= c['high'] < 1 and c['t0'] + c['t1'] >= 1, t   # t0 + t1 >= 1: no empty sets

def test_boundaries_and_nan():
    for t in S3_TASKS:
        lo, hi = CFG['tasks'][t]['low'], CFG['tasks'][t]['high']
        got = s3_set90([lo, hi, np.nextafter(lo, 0), np.nextafter(hi, 1), 0.0, 1.0, (lo + hi) / 2, np.nan], lo, hi).tolist()
        assert got == ['uncertain', 'uncertain', 'negative', 'positive', 'negative', 'positive', 'uncertain', None], (t, got)

def test_matches_conformal_definition():
    p = np.random.default_rng(0).random(20000)
    for t in S3_TASKS:
        c = CFG['tasks'][t]; q = p[(np.abs(p - c['low']) > 1e-9) & (np.abs(p - c['high']) > 1e-9)]; in0, in1 = q <= c['t0'], (1 - q) <= c['t1']
        assert not (~in0 & ~in1).any(); want = np.where(in0 & in1, 'uncertain', np.where(in0, 'negative', 'positive')); assert (s3_set90(q, c['low'], c['high']) == want).all(), t

def test_nan_guard_in_table():
    tab = pd.DataFrame({t: [0.5, np.nan, 0.0, 1.0] for t in S3_TASKS}); add_s3_sets(tab, CFG)
    for c in S3_SET_COLUMNS:
        assert pd.isna(tab[c].iloc[1]) and tab[c].iloc[2] == 'negative' and tab[c].iloc[3] == 'positive', c
    assert ',,,,,' in tab.to_csv(index=False)

def test_missing_block_raises():
    try:
        s3_sets_config({'pi90_halfwidth': {}}); raise AssertionError('no error')
    except ValueError as e:
        assert 's3_sets90' in str(e)

def test_old_weights_directory_is_reported():
    import tempfile
    from src.utils.checkpoint import REQUIRED_FILES, weights_problem
    with tempfile.TemporaryDirectory() as d:
        for n in REQUIRED_FILES:
            p = Path(d) / n; p.parent.mkdir(parents=True, exist_ok=True); p.write_text('{}')
        msg = weights_problem(d)
        assert msg and "s3_sets90" in msg and "older release" in msg, msg        # reported before the (slow) SHA-256 check and before the model is built

def test_weights_dir_config():
    d = os.environ.get('PERM_WEIGHTS_DIR')
    if not d:
        print('  (skipped: PERM_WEIGHTS_DIR not set)'); return False
    c = s3_sets_config(json.load(open(Path(d) / 'configs/calibration.json')))
    for t in S3_TASKS:
        assert all(c['tasks'][t][k] == RES[t][k] for k in ('n0', 'n1', 't0', 't1', 'low', 'high')), t

if __name__ == '__main__':
    fails = 0
    for name, fn in sorted((k, v) for k, v in globals().items() if k.startswith('test_') and callable(v)):
        try:
            r = fn(); print(('PASS ' if r is not False else 'SKIP ') + name)
        except Exception as e:  # noqa: BLE001
            fails += 1; print('FAIL', name, '->', type(e).__name__, str(e)[:300])
    sys.exit(1 if fails else 0)
