"""Download and cache ModelNet40 HDF5 dataset."""

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

# Download URLs in priority order (first working one wins)
_DOWNLOAD_URLS = [
    # HuggingFace mirror (most reliable)
    "https://huggingface.co/datasets/Msun/modelnet40/resolve/main/modelnet40_ply_hdf5_2048.zip",
    # Original Stanford URL (often down)
    "https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048.zip",
]

_EXPECTED_FILES = [
    "ply_data_train0.h5",
    "ply_data_train1.h5",
    "ply_data_train2.h5",
    "ply_data_train3.h5",
    "ply_data_train4.h5",
    "ply_data_test0.h5",
    "ply_data_test1.h5",
]

# SHA256 of the zip file from HuggingFace
_ZIP_SHA256 = "f01b8189281fae5790e39deb9f3eca86e446b771bdc665c6ad05f28d039b20e7"


class _DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


def _sha256(filepath: Path) -> str:
    """Compute SHA256 of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_retry(urls: list[str], dest: Path) -> None:
    """Try downloading from multiple URLs until one succeeds."""
    errors = []
    for url in urls:
        print(f"Downloading from {url} ...")
        try:
            with _DownloadProgressBar(
                unit="B", unit_scale=True, miniters=1, desc=dest.name
            ) as t:
                urllib.request.urlretrieve(url, dest, reporthook=t.update_to)
            return
        except Exception as e:
            print(f"  Failed: {e}")
            errors.append((url, e))
            if dest.exists():
                dest.unlink()

    msg = "\n".join(f"  {url}: {err}" for url, err in errors)
    raise RuntimeError(f"All download mirrors failed:\n{msg}")


def download_modelnet40(
    data_dir: str | Path = "~/.cache/pc3d_ssl",
    verify_checksum: bool = True,
) -> Path:
    """Download ModelNet40 HDF5 dataset if not already cached.

    Downloads a zip archive from a mirror, extracts the HDF5 files, and
    cleans up the zip.

    Args:
        data_dir: Directory to store the dataset.
        verify_checksum: Whether to verify zip checksum after download.

    Returns:
        Path to the dataset directory containing .h5 files.
    """
    data_dir = Path(data_dir).expanduser()
    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir = data_dir / "modelnet40_hdf5"

    # Check if already extracted
    if out_dir.exists() and all((out_dir / f).exists() for f in _EXPECTED_FILES):
        print(f"ModelNet40 already available at {out_dir}")
        return out_dir

    # Download zip
    zip_path = data_dir / "modelnet40_ply_hdf5_2048.zip"
    if not zip_path.exists():
        _download_with_retry(_DOWNLOAD_URLS, zip_path)

    # Verify checksum
    if verify_checksum:
        print("Verifying checksum...")
        actual = _sha256(zip_path)
        if actual != _ZIP_SHA256:
            print(f"Warning: checksum mismatch (expected {_ZIP_SHA256[:16]}..., "
                  f"got {actual[:16]}...). Proceeding anyway.")

    # Extract
    print("Extracting...")
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        # The zip contains a top-level directory; extract h5 files to out_dir
        for member in zf.namelist():
            basename = Path(member).name
            if basename.endswith(".h5"):
                # Extract to flat directory
                source = zf.open(member)
                target = out_dir / basename
                with open(target, "wb") as f:
                    shutil.copyfileobj(source, f)
                source.close()

    # Verify extraction
    missing = [f for f in _EXPECTED_FILES if not (out_dir / f).exists()]
    if missing:
        raise RuntimeError(f"Extraction incomplete, missing files: {missing}")

    # Clean up zip
    zip_path.unlink()
    print(f"ModelNet40 ready at {out_dir} ({len(_EXPECTED_FILES)} files)")

    return out_dir


def get_data_dir(data_dir: str | Path = "~/.cache/pc3d_ssl") -> Path:
    """Get the ModelNet40 data directory, downloading if needed."""
    expected = Path(data_dir).expanduser() / "modelnet40_hdf5"
    if not expected.exists() or not any(expected.glob("*.h5")):
        return download_modelnet40(data_dir, verify_checksum=False)
    return expected
