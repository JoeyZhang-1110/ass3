import os

# Anaconda's MKL-numpy and PyTorch each ship libiomp5md.dll on Windows; allow both to load.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
