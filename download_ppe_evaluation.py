"""Download author-published SH17 weights for research comparison, not training."""
from pathlib import Path
import hashlib
import json
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
URL = "https://github.com/ahmadmughees/SH17dataset/releases/download/v1/yolo8s.pt"


def main():
    target = ROOT / ".venv/models/sh17-yolo8s.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        session = requests.Session()
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1)))
        temp = target.with_suffix(".partial")
        with session.get(URL, stream=True, timeout=(20, 60)) as response:
            response.raise_for_status()
            with temp.open("wb") as output:
                for chunk in response.iter_content(1024*1024):
                    output.write(chunk)
            expected = int(response.headers.get("Content-Length", 0))
            if expected and temp.stat().st_size != expected:
                raise RuntimeError("Incomplete SH17 download")
        temp.replace(target)
    manifest = {"source": URL, "bytes": target.stat().st_size,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "purpose": "Research evaluation. SH17 dataset is CC BY-NC-SA 4.0; review terms before deployment.",
                "repository": "https://github.com/ahmadmughees/SH17dataset"}
    target.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
