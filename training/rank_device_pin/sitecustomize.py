"""Pin each torchrun rank to its own GPU at interpreter start (memory only).

Without this, ranks 1-3 each create a small CUDA context on GPU 0 before selecting their device,
which leaves GPU 0 roughly 1.2 GB short for vLLM colocate mode. Selecting the rank's device first
removes those contexts; it does not change any computation.

Only active when PIN_RANK_DEVICE=1 and LOCAL_RANK is set; marks the environment so child processes
skip it. Also chains the system sitecustomize, which this file shadows when placed on PYTHONPATH.
"""
import os
import sys

if (os.environ.get('PIN_RANK_DEVICE') == '1' and 'LOCAL_RANK' in os.environ
        and os.environ.get('RANK_DEVICE_PINNED') != '1'):
    os.environ['RANK_DEVICE_PINNED'] = '1'
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    except Exception as exc:  # never block interpreter start
        print(f'[rank_device_pin] skipped: {exc}')

_system = f'/usr/lib/python{sys.version_info.major}.{sys.version_info.minor}/sitecustomize.py'
if os.path.exists(_system):
    try:
        import importlib.util
        _spec = importlib.util.spec_from_file_location('_system_sitecustomize', _system)
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
    except Exception:
        pass
