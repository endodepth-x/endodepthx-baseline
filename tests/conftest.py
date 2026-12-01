import os

# Anaconda on Windows ships two OpenMP runtimes (numpy/MKL and torch); without this the process
# aborts with "OMP: Error #15" as soon as torch runs a parallel op. Harmless on Linux.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
