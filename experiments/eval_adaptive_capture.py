import json
import os
from pathlib import Path
import runpy
import sys
import numpy as np
import torch
from eval_order_safe import ordered_read

def safe(x):
    if isinstance(x, dict):
        return {str(k): safe(v) for (k, v) in x.items()}
    if isinstance(x, (list, tuple)):
        return [safe(v) for v in x]
    if torch.is_tensor(x):
        return safe(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return safe(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return x

def main():
    evaluator = Path(sys.argv[1]).resolve()
    sys.argv = [str(evaluator)] + sys.argv[2:]
    sys.path.insert(0, str(evaluator.parent))
    os.chdir(evaluator.parent)
    import stable_worldmodel as swm
    from stable_worldmodel.data import HDF5Dataset
    from broad_cem_solver import INSTANCES
    read = HDF5Dataset.get_row_data
    HDF5Dataset.get_row_data = lambda self, indices: ordered_read(read, self, indices)
    captures = []

    def wrap(original, name):

        def evaluate(self, *args, **kwargs):
            if 'video_path' in kwargs:
                kwargs['video_path'] = None
                kwargs['save_video'] = False
            metrics = original(self, *args, **kwargs)
            captures.append(dict(api=name, metrics=safe(metrics), episodes=safe(kwargs.get('episodes_idx')), start_steps=safe(kwargs.get('start_steps')), goal_offset=kwargs.get('goal_offset', kwargs.get('goal_offset_steps'))))
            return metrics
        return evaluate
    for name in ['evaluate', 'evaluate_from_dataset']:
        if hasattr(swm.World, name):
            setattr(swm.World, name, wrap(getattr(swm.World, name), name))
    runpy.run_path(str(evaluator), run_name='__main__')
    if len(INSTANCES) != 1 or not captures:
        raise RuntimeError('Missing unique solver or evaluation capture')
    result = dict(evaluations=captures, solver_timing=INSTANCES[0].timing_summary(), solver_trace=INSTANCES[0].export_trace())
    out = Path(os.environ['ADAPTIVE_CAPTURE'])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(safe(result), indent=2))
    print('ADAPTIVE_CAPTURE_SAVED', out, flush=True)
if __name__ == '__main__':
    main()
