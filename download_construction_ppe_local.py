"""Download and prepare the public construction-ppe dataset into data/construction_ppe."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests
from src.far_ppe_trainer import CONSTRUCTION_PPE_URL, extract_safe_zip, prepare_far_ppe_dataset

ROOT = Path(__file__).resolve().parent


def download_fast(url, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size > 1024 * 1024:
        return target
    head = requests.get(url, stream=True, timeout=(15, 30))
    head.raise_for_status()
    final_url = head.url
    size = int(head.headers.get("Content-Length", 0))
    accept_ranges = head.headers.get("Accept-Ranges", "")
    head.close()

    temp = target.with_suffix(target.suffix + ".partial")
    if size > 16 * 1024 * 1024 and "bytes" in accept_ranges.lower():
        with temp.open("wb") as f:
            f.truncate(size)
        chunk = 8 * 1024 * 1024
        ranges = [(a, min(size - 1, a + chunk - 1)) for a in range(0, size, chunk)]

        def fetch(bounds):
            s, e = bounds
            for attempt in range(4):
                try:
                    r = requests.get(final_url, headers={"Range": f"bytes={s}-{e}"}, timeout=(15, 60))
                    r.raise_for_status()
                    with temp.open("r+b") as out:
                        out.seek(s)
                        out.write(r.content)
                    return len(r.content)
                except Exception:
                    if attempt == 3:
                        raise

        done = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            for fut in as_completed([pool.submit(fetch, b) for b in ranges]):
                done += fut.result()
                print(f"Downloaded {done // 1024**2}/{size // 1024**2} MB", flush=True)
    else:
        with requests.get(final_url, stream=True, timeout=(20, 90)) as r:
            r.raise_for_status()
            done = 0
            with temp.open("wb") as out:
                for blk in r.iter_content(1024 * 1024):
                    out.write(blk)
                    done += len(blk)
                    if done % (20 * 1024 * 1024) < 1024 * 1024:
                        print(f"Downloaded {done // 1024**2} MB", flush=True)
    temp.replace(target)
    return target


def main():
    dest = ROOT / "data/construction_ppe"
    if (dest / "construction-ppe.zip").is_file() and (dest / "construction-ppe.zip").stat().st_size == 0:
        (dest / "construction-ppe.zip").unlink()
    archive = download_fast(CONSTRUCTION_PPE_URL, dest / "construction-ppe.zip")
    print("Extracting archive...", flush=True)
    extract_safe_zip(archive, dest / "raw")
    raw_root = dest / "raw/construction-ppe" if (dest / "raw/construction-ppe").is_dir() else dest / "raw"
    print("Building 4-class training & far-range tile dataset...", flush=True)
    yaml_path, manifest = prepare_far_ppe_dataset(raw_root, dest / "far_ppe_4class")
    archive.unlink(missing_ok=True)
    print("DONE:", yaml_path, manifest["counts"], flush=True)


if __name__ == "__main__":
    main()
