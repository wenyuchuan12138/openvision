"""Repeatable notebook setup without modifying libraries already in use."""
from importlib import metadata
from pathlib import Path
import subprocess
import sys
from packaging.requirements import Requirement
from packaging.version import Version, InvalidVersion


def requirements(path):
    path = Path(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("-r "):
            yield from requirements(path.parent / line[3:].strip())
        else:
            req = Requirement(line)
            if req.marker is None or req.marker.evaluate():
                yield req


def ensure_dependencies(path="requirements-colab.txt", _allow_install=True):
    missing = []
    for req in requirements(path):
        try:
            installed = metadata.version(req.name)
            if installed not in req.specifier:
                missing.append(f"{req}（已安装 {installed}）")
        except metadata.PackageNotFoundError:
            missing.append(f"{req}（未安装）")
    mapping = {"transformers": "transformers", "gradio": "gradio", "torch": "torch",
               "numpy": "numpy", "PIL": "pillow", "ultralytics": "ultralytics",
               "supervision": "supervision", "av": "av"}
    stale = []
    for module, distribution in mapping.items():
        loaded = sys.modules.get(module)
        version = getattr(loaded, "__version__", None)
        if version is not None:
            try:
                if Version(version).public != Version(metadata.version(distribution)).public:
                    stale.append(module)
            except (metadata.PackageNotFoundError, InvalidVersion):
                stale.append(module)
    if stale:
        raise RuntimeError("磁盘与内存版本不同：" + ", ".join(stale) + "。请重启会话后从第 1 步运行。")
    if not missing:
        print("依赖已满足，跳过重复安装。可以继续下一步。")
        return "ready"
    if not _allow_install:
        raise RuntimeError("安装后依赖仍未满足：" + "; ".join(missing))
    if any(name in sys.modules for name in ("transformers", "gradio", "ultralytics", "app", "src.recognition_service")):
        raise RuntimeError("需要安装或更新：" + "; ".join(missing) + "。模型库正在使用，请先重启会话，再从第 1 步运行。")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(path)], check=True)
    # Pip may also update an already imported transitive dependency such as numpy.
    return ensure_dependencies(path, _allow_install=False)
