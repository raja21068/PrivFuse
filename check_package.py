"""Checks this package. Run from the package folder: python check_package.py [--quick]

1. every file has the SHA-256 value listed in MANIFEST_SHA256.txt
2. the frozen code and plans have the hash values recorded before the experiments
3. the automated tests pass
4. tables, numbers and analysis files are recomputed from the stored results in a temporary copy and compared with the stored ones
--quick leaves out the slow analyses of step 4 (SLOW below).
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
QUICK = '--quick' in sys.argv
SLOW = {'v7_analyze_test', 'v6_bootstrap', 'r1_report'}
STAD = 'features/tcga_stad_biomedclip.npz'
# scripts of one group are independent of each other; later groups read the output of earlier ones
GROUPS = [
    ['v7_analyze_test', 'v6_bootstrap', 'v6_analyze', 'v6_analyze_camelyon', 'v6_analyze_ensemble', 'v6_analyze_ext', 'v7_analyze_cluster',
     'v7_analyze_sim', 'v7_diag_macros', 'v7_ratio_table', 'v8_attribution', f'v11_analysis {STAD}'],
    ['r1_report', 'r1_loo_report', 'kbs_components', 'kbs_fig_mechanism', 'kbs_fig_regime', 'kbs_fig_stad', 'kbs_nc_summary', 'kbs_negtransfer',
     'kbs_robustness', 'kbs_tables', 'kbs_tables_mcc', 'kbs_v11_report', 'kbs_wins', 'r1_dataset_counts'],
    ['kbs_summary_table'], ['r1_tables', 'r1_supp_tables'], ['r1_figures 4 5 6 7 8', 'r1_supp_figs', 'r1_supp_format']]
bad = []


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def say(ok, text):
    print(('OK    ' if ok else 'FAIL  ') + text, flush=True)
    if not ok: bad.append(text)


def check_list(lines, base, name):
    items = [m.groups() for m in (re.match(r'([0-9a-f]{64}) [ *](.+)', l.strip()) for l in lines) if m]
    wrong = [f for h, f in items if not (base / f).is_file() or sha(base / f) != h]
    say(bool(items) and not wrong, f'{name}: {len(items) - len(wrong)} of {len(items)} files agree' + (f', not: {wrong[:5]}' if wrong else ''))


def text(p): return p.read_bytes().replace(b'\r\n', b'\n')


NUM = re.compile(r'-?\d+\.?\d*(?:e[-+]?\d+)?', re.I)


def equal(a, b):
    """Same text; numbers may differ by a relative 1e-6 (last digits depend on the numerical library)."""
    x, y = text(a), text(b)
    if x == y: return True
    x, y = x.decode('utf8'), y.decode('utf8')
    return NUM.sub('#', x) == NUM.sub('#', y) and all(abs(float(p) - float(q)) <= 1e-6 * max(1, abs(float(p))) for p, q in zip(NUM.findall(x), NUM.findall(y)))


def main():
    try: import matplotlib, numpy, pandas, pytest, scipy, sklearn, statsmodels  # noqa: F401
    except ImportError as e: sys.exit(f'{e}. Please run first: pip install -r requirements.txt')
    check_list((ROOT / 'MANIFEST_SHA256.txt').read_text('utf8').splitlines(), ROOT, 'manifest')
    f = ROOT / '03_Evidence/protocol/frozen_v11'
    check_list((ROOT / '03_Evidence/protocol/V11_FROZEN_HASHES.txt').read_text('utf8').splitlines(), f, 'external validation, frozen files')
    f = ROOT / '03_Evidence/protocol/frozen_r1'
    check_list((f / 'HASHES.txt').read_text('utf8').splitlines(), ROOT, 'revision experiments, frozen files')
    env = dict(os.environ, PYTHONPATH='src', PYTHONIOENCODING='utf8', MPLBACKEND='Agg', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        W = Path(t) / 'package'; shutil.copytree(ROOT, W, ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache'))
        cwd = W / '02_Code'

        def run(cmd):
            r = subprocess.run([sys.executable] + cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding='utf8', errors='replace')
            return r.returncode, r.stdout, r.stderr
        start = {p: p.stat().st_mtime_ns for p in W.rglob('*') if p.is_file()}; n = fail = 0
        tex = ThreadPoolExecutor(2); tests = [tex.submit(run, ['-m', 'pytest', '-q', f'tests/{f.name}', '-p', 'no:cacheprovider']) for f in sorted((cwd / 'tests').glob('test_*.py'))]
        for g in GROUPS:
            g = [s for s in g if not (QUICK and s.split()[0] in SLOW)]
            with ThreadPoolExecutor(3) as ex:
                for s, (c, o, e) in zip(g, ex.map(lambda s: run([f'scripts/{s.split()[0]}.py'] + s.split()[1:]), g)):
                    n += 1; fail += bool(c)
                    if c: say(False, f'{s} stopped: {(e.strip().splitlines() or [""])[-1][:200]}')
        res = [f.result() for f in tests]; tex.shutdown()
        say(all(c == 0 for c, _, _ in res), f'automated tests: {sum(int(x) for _, o, _ in res for x in re.findall(r"([0-9]+) passed", o))} passed'
            + ''.join('; ' + ((o + e).strip().splitlines() or [''])[-1] for c, o, e in res if c))
        say(not fail, f'{n - fail} of {n} analysis scripts finished')
        same, diff = 0, []
        for p, m in start.items():
            if p.suffix in ('.tex', '.csv', '.json', '.txt', '.md') and (not p.exists() or p.stat().st_mtime_ns != m):
                r = p.relative_to(W)
                if p.exists() and equal(ROOT / r, p): same += 1
                else: diff.append(str(r))
        say(same > 0 and not diff, f'{same} recomputed files agree with the stored ones' + (f'; different: {diff}' if diff else ''))
    print('\nRESULT:', 'all checks passed' if not bad else f'{len(bad)} check(s) failed')
    return bool(bad)


if __name__ == '__main__':
    sys.exit(main())
