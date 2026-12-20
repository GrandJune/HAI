"""Load the library built by slurm_hybrid in this experiment's directory."""

import ctypes
from pathlib import Path


library = Path(__file__).resolve().with_name("libhai.so")
if not library.is_file():
    raise FileNotFoundError("Run 'bash slurm_hybrid --build-only' in HAI_Baseline_C first.")
lib = ctypes.CDLL(str(library))
