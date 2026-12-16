"""CPU runtime settings."""
import os


DEFAULT_MAX_THREADS = 8   # feature generation is single-threaded and throughput saturates near 8 threads; more only slows the network down


def configure_cpu(num_threads=None):
    """Set intra-op threads (torch / BLAS). Must be called before the first heavy computation.
    Default: min(8, CPUs available to this process), not torch's default, which uses every core of a large node and runs several times slower."""
    import torch
    if not num_threads:
        num_threads = min(DEFAULT_MAX_THREADS, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1))
    os.environ["OMP_NUM_THREADS"] = str(num_threads); os.environ["MKL_NUM_THREADS"] = str(num_threads)
    torch.set_num_threads(int(num_threads))
    return torch.get_num_threads()


def device_problem(device="cpu"):
    """Message if the device is not supported, else None."""
    if str(device).lower() != "cpu":
        return "perm-1-mono is released as a CPU model (fp32); use --device cpu"
    return None
