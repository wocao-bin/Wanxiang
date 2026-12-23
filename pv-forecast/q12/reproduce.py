"""Run the bundled Wanxiang example or an explicitly supplied upstream checkout."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMIT = '065315cc5542dcdc6963332a47c5f21e691dbae8'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('checkout', nargs='?', type=Path,
                    help='Optional upstream Git checkout at ' + COMMIT)
args = parser.parse_args()
repo = ROOT.parents[1]
if args.checkout is not None:
    repo = args.checkout.resolve()
    rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    if rev != COMMIT:
        raise ValueError('Please check out ' + COMMIT)
source = repo / 'packages' / 'energy-expert'
if not (source / 'dataset' / 'PVOD' / 'station00.csv').is_file():
    raise SystemExit('请解压完整仓库，保留 packages/energy-expert 下的代码和数据。')

env = dict(os.environ, PYTHONPATH=str(source), PYTHONUTF8='1', MPLBACKEND='Agg',
           PYTHONHASHSEED='42', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
           MKL_NUM_THREADS='1')
command = [sys.executable, 'examples/pvod_models_pipeline.py', 'dataset/PVOD/station00.csv',
           '--models','SeasonalNaive','AutoRidge','--h','96','--step','96',
           '--season-length','96','--num-samples','3','--top-k','2','--plot',
           '--plot-seed','42','--output',str(ROOT/'official')]
subprocess.run(command,cwd=source,env=env,check=True)
subprocess.run([sys.executable,str(ROOT/'compare.py'),str(source)],env=env,cwd=ROOT,check=True)
