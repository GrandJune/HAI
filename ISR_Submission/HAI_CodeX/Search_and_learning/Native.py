"""Load the library built by build.sh in this experiment's directory."""

import ctypes
from pathlib import Path


library = Path(__file__).resolve().with_name("libhai.so")
if not library.is_file():
    raise FileNotFoundError("Run 'bash build.sh' from the experiment folder.")
lib = ctypes.CDLL(str(library))
