"""Print installed versions and accelerator diagnostics without requiring a GPU."""

from importlib import metadata
import platform


def probe(get_value, fallback="unknown"):
    """Keep reporting other fields if an optional package or driver is missing."""
    try:
        return get_value()
    except Exception:
        return fallback


def main():
    """Describe the build separately from the hardware visible to this process."""
    print(f"Python version: {platform.python_version()}")
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "hyperopt"):
        print(f"{package} version:", probe(lambda: metadata.version(package), "not installed"))
    try:
        from deepcarskit._vendor import recbole
        print("Bundled RecBole version:", recbole.__version__)
    except ImportError:
        print("Bundled RecBole version: unavailable")
    try:
        import torch
    except Exception:
        # Imports can fail even with installed metadata, e.g. missing shared libraries.
        torch = None
    print("PyTorch version:", probe(lambda: torch.__version__, "unavailable"))

    def build():
        cuda = torch.version.cuda
        return f"CUDA {cuda}" if cuda else "CPU"

    print("PyTorch build:", probe(build))
    print("CUDA available:", probe(lambda: torch.cuda.is_available()))
    count = probe(lambda: torch.cuda.device_count())
    print("CUDA device count:", count)
    if isinstance(count, int) and count > 0:
        for index in range(count):
            print(f"CUDA device {index}:", probe(lambda: torch.cuda.get_device_name(index)))
    else:
        print("CUDA device names:", "none" if count == 0 else "unknown")
    print("cuDNN available:", probe(lambda: torch.backends.cudnn.is_available()))
    print("DeepCARSKit version:", probe(lambda: metadata.version("deepcarskit"), "not installed"))


if __name__ == "__main__":
    main()
