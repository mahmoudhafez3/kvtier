import sys
import time
import types

from kvtier.runtime.throttle import wrap_method


def test_wrapped_read_is_limited_to_the_link_rate_and_returns_the_original_result():
    class Disk:
        def read_file(self, key, buffer, path):
            return "ok"
    mod = types.ModuleType("fake_disk")
    mod.Disk = Disk
    wrap_method(mod, "Disk", "read_file", bytes_per_s=1e6)            # 1 MB/s
    buf = bytearray(100_000)                                         # 0.1 MB -> >= 0.1 s per read, shared
    t0 = time.perf_counter()
    assert Disk().read_file("k", buf, "p") == "ok"
    Disk().read_file("k", buf, "p")
    assert time.perf_counter() - t0 >= 0.19


def test_sitecustomize_is_inert_without_the_env_var(monkeypatch):
    monkeypatch.delenv("KVTIER_DISK_GBPS", raising=False)
    sys.modules.pop("sitecustomize", None)
    before = list(sys.meta_path)
    import importlib
    importlib.import_module("sitecustomize")
    assert list(sys.meta_path) == before


def test_post_import_hook_patches_a_module_when_it_is_first_imported(tmp_path, monkeypatch):
    pkg = tmp_path / "fakepkg_kv"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "disk.py").write_text("class LocalDiskBackend:\n    def read_file(self, key, buffer, path):\n        return 'ok'\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    from kvtier.runtime import throttle
    finder = throttle._PostImport("fakepkg_kv.disk", lambda m: throttle.wrap_method(m, "LocalDiskBackend", "read_file", 1e6))
    monkeypatch.setattr(sys, "meta_path", [finder] + sys.meta_path)
    import importlib
    mod = importlib.import_module("fakepkg_kv.disk")
    assert hasattr(mod.LocalDiskBackend.read_file, "__wrapped__")
    t0 = time.perf_counter()
    assert mod.LocalDiskBackend().read_file("k", bytearray(150_000), "p") == "ok"
    assert time.perf_counter() - t0 >= 0.14
