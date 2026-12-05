import os
from pathlib import Path
import runpy
import sys

def ordered_read(original, dataset, indices):
    import numpy as np
    if isinstance(indices, slice) or np.isscalar(indices):
        return original(dataset, indices)
    rows = np.asarray(indices)
    if rows.ndim != 1 or rows.dtype.kind not in 'iu':
        return original(dataset, indices)
    if len(rows) < 2 or np.all(rows[1:] > rows[:-1]):
        return original(dataset, indices)
    (unique, inverse) = np.unique(rows, return_inverse=True)
    values = original(dataset, unique)
    return {key: value[inverse] for (key, value) in values.items()}

def main():
    evaluator = Path(sys.argv[1]).resolve()
    sys.argv = [str(evaluator)] + sys.argv[2:]
    sys.path.insert(0, str(evaluator.parent))
    os.chdir(evaluator.parent)
    from stable_worldmodel.data import HDF5Dataset
    original = HDF5Dataset.get_row_data
    HDF5Dataset.get_row_data = lambda self, indices: ordered_read(original, self, indices)
    print('Order-preserving HDF5 read adapter enabled', flush=True)
    runpy.run_path(str(evaluator), run_name='__main__')
if __name__ == '__main__':
    main()
