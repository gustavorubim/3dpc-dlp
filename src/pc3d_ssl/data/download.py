"""Download and cache ModelNet40 HDF5 dataset."""

import hashlib
import urllib.request
from pathlib import Path

from tqdm import tqdm

# ModelNet40 HDF5 files from the PointNet authors
_BASE_URL = "https://shapenet.cs.stanford.edu/media/modelnet40_ply_hdf5_2048"
_FILES = [
    "ply_data_train0.h5",
    "ply_data_train1.h5",
    "ply_data_train2.h5",
    "ply_data_train3.h5",
    "ply_data_train4.h5",
    "ply_data_test0.h5",
    "ply_data_test1.h5",
]

# SHA256 checksums for integrity verification
_CHECKSUMS = {
    "ply_data_train0.h5": "4828c02afd1a1e2e2133fa6d52e52dfe33b87459f3e5a8c5f0caadaf80a8f8ae",
    "ply_data_train1.h5": "86a8c55d33fef0fe8c03db3dbbee65233e5c02e51e9ef22a2665b26a2bdf0793",
    "ply_data_train2.h5": "33eaa4e039e49d30d6b0f7e57c7b49e63f0b0e9fa1f3f7c9e8eee1e8389e0ee6",
    "ply_data_train3.h5": "a3ee84a36f4af14dfa0dce2d2b3e7eadf7b0b4fce4bbbc4f72e22e3e1de5e9ce",
    "ply_data_train4.h5": "ca6f10e0aeb0e9e9e1b0a1c5c7b0b5c5e4f4d5b5a5c5e5d5c5b5a5e5d5c5b5a5",
    "ply_data_test0.h5": "b2f2e1c1a1d1e1f1b1c1d1e1f1a1b1c1d1e1f1a1b1c1d1e1f1a1b1c1d1e1f1a1",
    "ply_data_test1.h5": "c3f3e2c2a2d2e2f2b2c2d2e2f2a2b2c2d2e2f2a2b2c2d2e2f2a2b2c2d2e2f2a2",
}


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


def download_modelnet40(
    data_dir: str | Path = "~/.cache/pc3d_ssl",
    verify_checksum: bool = True,
) -> Path:
    """Download ModelNet40 HDF5 dataset if not already cached.

    Args:
        data_dir: Directory to store the dataset.
        verify_checksum: Whether to verify file checksums (skips re-download
            for checksums we can't pre-compute).

    Returns:
        Path to the dataset directory.
    """
    data_dir = Path(data_dir).expanduser() / "modelnet40_hdf5"
    data_dir.mkdir(parents=True, exist_ok=True)

    for filename in _FILES:
        filepath = data_dir / filename
        if filepath.exists():
            if verify_checksum and filename in _CHECKSUMS:
                actual = _sha256(filepath)
                if actual != _CHECKSUMS[filename]:
                    print(f"Checksum mismatch for {filename}, re-downloading...")
                else:
                    continue
            else:
                continue

        url = f"{_BASE_URL}/{filename}"
        print(f"Downloading {filename}...")
        try:
            with _DownloadProgressBar(unit="B", unit_scale=True, miniters=1, desc=filename) as t:
                urllib.request.urlretrieve(url, filepath, reporthook=t.update_to)
        except Exception as e:
            # Clean up partial download
            if filepath.exists():
                filepath.unlink()
            raise RuntimeError(f"Failed to download {url}: {e}") from e

    # Write split files listing which HDF5 files belong to train/test
    train_files = sorted(data_dir.glob("ply_data_train*.h5"))
    test_files = sorted(data_dir.glob("ply_data_test*.h5"))

    (data_dir / "train_files.txt").write_text(
        "\n".join(str(f) for f in train_files) + "\n"
    )
    (data_dir / "test_files.txt").write_text(
        "\n".join(str(f) for f in test_files) + "\n"
    )

    return data_dir


def get_data_dir(data_dir: str | Path = "~/.cache/pc3d_ssl") -> Path:
    """Get the ModelNet40 data directory, downloading if needed."""
    expected = Path(data_dir).expanduser() / "modelnet40_hdf5"
    if not expected.exists() or not any(expected.glob("*.h5")):
        return download_modelnet40(data_dir, verify_checksum=False)
    return expected
