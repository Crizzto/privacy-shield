"""Privacy Shield + Presencia Inteligente: ultra-lightweight local vision daemon."""

import os

# Configure single-threaded native math/CV libraries BEFORE numpy or cv2 is imported anywhere.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

__version__ = "1.0.1"
