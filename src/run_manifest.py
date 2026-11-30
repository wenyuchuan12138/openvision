"""Small reproducibility record without credentials or user paths."""
import hashlib
import os
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path


def run_manifest():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    dependencies = {}
    for name in ("torch", "transformers", "ultralytics"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = None
    return {"source_sha256": digest.hexdigest(), "dependencies": dependencies,
            "vlm_enabled": bool(os.getenv("OPENVISION_VLM_MODEL")),
            "threshold": .3, "text_threshold": .25,
            "note": "默认入口配置记录；源代码摘要用于区分版本，权重内容未计算哈希。"}
