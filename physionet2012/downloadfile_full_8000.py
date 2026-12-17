"""
downloadfile_full_8000.py

Download the 8000-record PhysioNet/CinC Challenge 2012 dataset used for
local training/validation experiments: set-a + set-b.

Output structure:
    physionet2012/
        Outcomes-a.txt
        Outcomes-b.txt
        set-a/
            *.txt
        set-b/
            *.txt

Why this version:
    The original script only downloaded set-a and Outcomes-a.txt.
    This version downloads both set-a and set-b, i.e. 4000 + 4000 records.
"""

import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://physionet.org/files/challenge-2012/1.0.0/"
OUT_DIR = Path(__file__).resolve().parent / "physionet2012"

# 8000 records = set-a + set-b
SETS_TO_DOWNLOAD = ["set-a", "set-b"]
OUTCOMES_TO_DOWNLOAD = ["Outcomes-a.txt", "Outcomes-b.txt"]

CHUNK_SIZE = 1024 * 1024
TIMEOUT = 60
MAX_RETRIES = 3


def request_with_retry(url: str, *, stream: bool = False) -> requests.Response:
    """GET a URL with basic retry handling."""
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, stream=stream, timeout=TIMEOUT)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            if exc.response is not None:
                exc.response.close()
            last_error = exc
            print(f"[Retry {attempt}/{MAX_RETRIES}] Failed: {url}")
            print(f"  Reason: {exc}")
            if attempt < MAX_RETRIES:
                time.sleep(2 * attempt)

    raise RuntimeError(f"Failed after {MAX_RETRIES} attempts: {url}") from last_error


def download_file(url: str, save_path: Path) -> bool:
    """
    Download one file.

    Returns True if downloaded, False if skipped because file already exists.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if save_path.exists() and save_path.stat().st_size > 0:
        print(f"Skip: {save_path}")
        return False

    tmp_path = save_path.with_suffix(save_path.suffix + ".part")
    if tmp_path.exists():
        tmp_path.unlink()

    print(f"Downloading: {url}")
    with request_with_retry(url, stream=True) as response:
        with open(tmp_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    f.write(chunk)

    tmp_path.replace(save_path)
    return True


def list_txt_files_from_directory(directory_url: str) -> list[str]:
    """Read PhysioNet directory page and return all linked .txt files."""
    with request_with_retry(directory_url, stream=False) as response:
        soup = BeautifulSoup(response.text, "html.parser")

    txt_files = []
    for a in soup.find_all("a"):
        href = a.get("href", "")
        if href.endswith(".txt"):
            txt_files.append(href)

    # Sort for deterministic order.
    return sorted(set(txt_files))


def download_outcomes() -> None:
    """Download Outcomes-a.txt and Outcomes-b.txt."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for outcome_name in OUTCOMES_TO_DOWNLOAD:
        outcome_url = urljoin(BASE_URL, outcome_name)
        save_path = OUT_DIR / outcome_name
        download_file(outcome_url, save_path)


def download_record_set(set_name: str) -> int:
    """Download all .txt patient records from one set directory."""
    set_url = urljoin(BASE_URL, f"{set_name}/")
    set_dir = OUT_DIR / set_name
    set_dir.mkdir(parents=True, exist_ok=True)

    txt_files = list_txt_files_from_directory(set_url)
    if not txt_files:
        raise RuntimeError(f"No .txt files found at {set_url}")

    for filename in txt_files:
        file_url = urljoin(set_url, filename)
        save_path = set_dir / filename
        download_file(file_url, save_path)

    return len(txt_files)


def count_downloaded_records(set_name: str) -> int:
    """Count downloaded patient .txt files in a set directory."""
    set_dir = OUT_DIR / set_name
    if not set_dir.exists():
        return 0
    return len(list(set_dir.glob("*.txt")))


def main() -> None:
    print("Start downloading PhysioNet/CinC Challenge 2012 set-a + set-b...")
    print(f"Output directory: {OUT_DIR.resolve()}")

    download_outcomes()

    expected_counts = {}
    for set_name in SETS_TO_DOWNLOAD:
        expected_counts[set_name] = download_record_set(set_name)

    print("\nDownload summary")
    print("----------------")
    total = 0
    for set_name in SETS_TO_DOWNLOAD:
        count = count_downloaded_records(set_name)
        total += count
        expected = expected_counts.get(set_name, "unknown")
        print(f"{set_name}: {count} / {expected} txt files")

    for outcome_name in OUTCOMES_TO_DOWNLOAD:
        path = OUT_DIR / outcome_name
        status = "OK" if path.exists() and path.stat().st_size > 0 else "MISSING"
        print(f"{outcome_name}: {status}")

    print(f"Total downloaded patient records: {total}")

    if total != 8000:
        print("\nWarning: expected 8000 patient records for set-a + set-b.")
        print("Please check whether the PhysioNet directory listing changed or the download was interrupted.")
    else:
        print("\nDone. Full 8000-record dataset downloaded successfully.")


if __name__ == "__main__":
    main()
