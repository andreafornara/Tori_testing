"""Invariant tori of an Xsuite line, one by one, and their spectra. How to use them: the scripts in examples/."""
import os
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')        # GPUs numbered as in nvidia-smi
from .launch import find_tori
from .resonances import resonances
