"""Code-only fallback for Colab before the updated GitHub branch is available."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parent


def main(output=ROOT / "outputs/assistant_upgrade"):
    output.mkdir(parents=True, exist_ok=True)
    names = ["notebook_bootstrap.py", "app.py", "train_far_ppe.py", "tests/benchmark_camera_distance.py",
             "requirements.txt", "requirements-colab.txt", "download_ppe_evaluation.py",
             "COLAB_GUIDE.md", "UPGRADE_ACCEPTANCE.md", "IMAGE_WORKBENCH_GUIDE.md", "VIDEO_WORKBENCH_GUIDE.md", "STUDIO_GUIDE.md", "notebooks/openvision_colab.ipynb"]
    paths = [ROOT / name for name in names]+list((ROOT / "src").glob("*.py"))+list((ROOT / "src").glob("camera_*.js"))
    paths.append(ROOT / "src/workspace.css")
    archive = output / "openvision_colab_code.zip"
    manifest = {}
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in paths:
            name = path.relative_to(ROOT).as_posix()
            manifest[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            bundle.write(path, name)
        bundle.writestr("build_manifest.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(archive) as bundle:
        assert bundle.testzip() is None
        assert not any(name.startswith(("data/", "outputs/", ".venv/", ".git/")) for name in bundle.namelist())
    print(archive)


if __name__ == "__main__":
    main()
