"""Download official evaluation weights with explicit progress and timeouts."""
from pathlib import Path
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed


def download_weight(url, target, size):
    """Validated HTTP ranges; workers write disjoint byte ranges."""
    temp = target.with_suffix(target.suffix + ".partial")
    with temp.open("wb") as output:
        output.truncate(size)
    chunk_size = 8 * 1024 * 1024
    ranges = [(a, min(size - 1, a + chunk_size - 1)) for a in range(0, size, chunk_size)]
    def fetch(bounds):
        start, end = bounds
        for attempt in range(3):
            try:
                r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(20, 60))
                r.raise_for_status()
                if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}" or len(r.content) != end - start + 1:
                    raise RuntimeError("Invalid range response")
                with temp.open("r+b") as output:
                    output.seek(start)
                    output.write(r.content)
                return len(r.content)
            except Exception:
                if attempt == 2:
                    raise
    total = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in as_completed([pool.submit(fetch, bounds) for bounds in ranges]):
            total += future.result()
            print(f"weight: {total // 1024**2}/{size // 1024**2} MB", flush=True)
    temp.replace(target)

ROOT = Path(__file__).resolve().parent


def download(url, target):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.name == "model.safetensors":
        head = requests.head(url, allow_redirects=True, timeout=20)
        head.raise_for_status()
        size = int(head.headers.get("Content-Length", 0))
        if size > 0:
            download_weight(url, target, size)
            return
    temp = target.with_suffix(target.suffix + ".partial")
    with requests.get(url, stream=True, timeout=(20, 60)) as response:
        response.raise_for_status()
        size = int(response.headers.get("Content-Length", 0))
        total = 0
        mark = 0
        with temp.open("wb") as output:
            for chunk in response.iter_content(1024 * 1024):
                output.write(chunk)
                total += len(chunk)
                if total - mark >= 100 * 1024 * 1024:
                    print(f"{target.name}: {total // 1024**2}/{size // 1024**2} MB", flush=True)
                    mark = total
        if size and total != size:
            raise RuntimeError(f"Incomplete download: {target}")
    temp.replace(target)
    print(f"READY {target.name}", flush=True)


if __name__ == "__main__":
    repo = "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_grit_v3det"
    metadata = requests.get(f"https://huggingface.co/api/models/{repo}", timeout=25).json()
    for item in metadata["siblings"]:
        name = item["rfilename"]
        if name.endswith((".json", ".txt")) or name == "model.safetensors":
            download(f"https://huggingface.co/{repo}/resolve/main/{name}",
                     ROOT / ".venv/models/mm_grounding_dino_tiny_o365v1_goldg_grit_v3det" / name)
    download("https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt",
             ROOT / "yolo11n-pose.pt")
