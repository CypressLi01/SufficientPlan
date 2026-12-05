import argparse, json
from pathlib import Path
from . import select
p = argparse.ArgumentParser(description='Replay PSBC on paired calibration outcomes only')
p.add_argument('outcomes', type=Path)
p.add_argument('--cap', type=int, default=600)
p.add_argument('--delta', type=float, default=0.02)
p.add_argument('--threshold', type=float, default=0.95)
p.add_argument('--full-budget', type=int, default=9000)
p.add_argument('--method', choices=['psbc', 'empirical', 'fixed_posterior', 'ordered_fixed'], default='psbc')
a = p.parse_args()
raw = json.loads(a.outcomes.read_text())
vectors = {int(k): v for (k, v) in raw.items()}
if any((not isinstance(v, list) or any((type(x) not in (bool, int) or x not in (0, 1) for x in v)) for v in vectors.values())):
    p.error('Expected budget keys mapped to arrays of binary outcomes')
print(json.dumps(select(vectors, a.method, a.cap, delta=a.delta, tau=a.threshold, full_budget=a.full_budget), indent=2))
