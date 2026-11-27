"""PyInstaller entry point (distinct name so it doesn't shadow the privacy_shield package)."""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

from privacy_shield.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
