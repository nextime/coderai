# coderai: load an engine's prebuilt torch extensions instead of rebuilding them.
#
# Installed into a managed engine's venv (with a .pth line that imports it) by the engine's
# build script. Off unless CODERAI_PREBUILT_EXT=1, which coderai's adapter sets at launch.
#
# Engines such as glm-flash-lite compile their CUDA extensions with
# torch.utils.cpp_extension.load(name, sources, build_directory=...) at import time. The build
# step runs those once, so the .so files exist -- but every later load() asks ninja again, and
# ninja's dependency files name the CUDA toolkit's headers, which a runtime image without the
# toolkit does not have: it rebuilds, needs nvcc, and fails. With this switch, a load() whose
# <build_directory>/<name>.so exists imports that file, exactly as load() does after a build.
import os
import sys

if os.environ.get("CODERAI_PREBUILT_EXT") == "1":
    import importlib.abc
    import importlib.util

    _TARGET = "torch.utils.cpp_extension"

    def _patch(mod):
        orig = mod.load

        def load(name, sources, *args, **kwargs):
            d = kwargs.get("build_directory")
            if d is None and len(args) >= 5:
                d = args[4]
            if d is None:
                try:
                    d = mod._get_build_directory(name, False)
                except Exception:
                    d = None
            so = os.path.join(d, name + ".so") if d else ""
            if so and os.path.isfile(so) and kwargs.get("is_python_module", True):
                return mod._import_module_from_library(name, d, True)
            return orig(name, sources, *args, **kwargs)

        load.__wrapped__ = orig
        mod.load = load

    class _Hook(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != _TARGET:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None:
                return spec
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                _patch(module)

            spec.loader.exec_module = exec_module
            return spec

    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
        sys.meta_path.insert(0, _Hook())
