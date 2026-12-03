"""Auto-imported by Python when src/ is on PYTHONPATH. Installs the opt-in tier throttle (see kvtier/runtime/throttle.py)."""
import os

if os.environ.get("KVTIER_DISK_GBPS"):
    try:
        import importlib.util  # noqa: F401
        from kvtier.runtime.throttle import install_disk_throttle
        install_disk_throttle(float(os.environ["KVTIER_DISK_GBPS"]))
    except Exception as ex:  # never break the interpreter
        print("kvtier throttle not installed:", ex)
