#!/usr/bin/env python3
"""Download the shared VGG16 and DISTS weights, preferring hf-mirror.com."""

import argparse
import hashlib
import os
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BMT_ROOT = os.environ.get("BM_ROOT")
if BMT_ROOT is None and PROJECT_ROOT.parent.name == "code":
    if (PROJECT_ROOT.parent / "FastRender-pcflow2").is_dir():
        BMT_ROOT = PROJECT_ROOT.parent.parent
DEFAULT_MODEL_ROOT = Path(
    os.environ.get("MODEL_ROOT")
    or (Path(BMT_ROOT) / "model" if BMT_ROOT else PROJECT_ROOT / "models")
)

# timm republishes the original torchvision VGG16 weights. FrozenDISTS reads
# only features.*, whose names and shapes match both checkpoint formats.
VGG_TIMM_SHA256 = "1d677a45f252c18f796d56251b7584e9fdc977dc3053ea0b2cd25d519f5d0fb2"
VGG_TORCHVISION_SHA256 = "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0"
DISTS_SHA256 = "f5e65c96230b7f6ca995691647d482237e4cab8a50c5c4a5784f219ef0748218"
WEIGHTS = {
    "vgg16.pth": (
        ("https://hf-mirror.com/timm/vgg16.tv_in1k/resolve/"
         "b8d8aa2dd860af9233c8c67385a8097fd6c35d3f/pytorch_model.bin", VGG_TIMM_SHA256),
        ("https://download.pytorch.org/models/vgg16-397923af.pth", VGG_TORCHVISION_SHA256),
    ),
    "dists.pt": (
        ("https://hf-mirror.com/chaofengc/IQA-PyTorch-Weights/resolve/main/"
         "DISTS_weights-f5e65c96.pth", DISTS_SHA256),
        ("https://raw.githubusercontent.com/dingkeyan93/DISTS/master/"
         "DISTS_pytorch/weights.pt", DISTS_SHA256),
    ),
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(destination, sources):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if sha256_file(destination) in {digest for _, digest in sources}:
            print(f"Already verified: {destination}", flush=True)
            return
        print(f"Existing file has a different SHA-256; downloading a verified replacement: {destination}", flush=True)

    last_error = None
    for url, digest in sources:
        # Different serializations of VGG must use separate partial files.
        partial = destination.with_name(f"{destination.name}.{digest[:8]}.part")
        for attempt in range(1, 4):
            try:
                if partial.is_file() and sha256_file(partial) == digest:
                    partial.replace(destination)
                    print(f"Verified: {destination}", flush=True)
                    return
                offset = partial.stat().st_size if partial.exists() else 0
                headers = {"User-Agent": "FastRender-MaskDISTS-downloader/1.0", "Accept-Encoding": "identity"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                print(f"Downloading {destination.name} from {url} (attempt {attempt}/3)", flush=True)
                with urlopen(Request(url, headers=headers), timeout=60) as response:
                    if response.status == 206:
                        content_range = response.headers.get("Content-Range", "")
                        if not content_range.startswith(f"bytes {offset}-"):
                            raise OSError(f"Unexpected Content-Range: {content_range}")
                        mode = "ab"
                    else:
                        offset = 0
                        mode = "wb"
                    length = response.headers.get("Content-Length")
                    expected_size = offset + int(length) if length else None
                    received = offset
                    with partial.open(mode) as output:
                        for chunk in iter(lambda: response.read(8 * 1024 * 1024), b""):
                            output.write(chunk)
                            received += len(chunk)
                            print(f"\r{destination.name}: {received / 1024**2:.1f} MiB", end="", flush=True)
                    print(flush=True)
                if expected_size is not None and received != expected_size:
                    raise OSError(f"Incomplete response: {received}/{expected_size} bytes")
                if sha256_file(partial) != digest:
                    partial.unlink()
                    raise OSError("SHA-256 verification failed")
                partial.replace(destination)
                print(f"Verified: {destination}", flush=True)
                return
            except (HTTPError, URLError, TimeoutError, OSError) as error:
                last_error = error
                print(f"Download failed: {error}", flush=True)
                if isinstance(error, HTTPError):
                    if error.code == 416:
                        partial.unlink(missing_ok=True)
                    if error.code in (401, 403, 404):
                        break
                if attempt < 3:
                    time.sleep(2 * attempt)
    raise RuntimeError(f"Could not download {destination}: {last_error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_ROOT,
                        help="Directory for vgg16.pth and dists.pt (defaults to MODEL_ROOT, BM_ROOT/model, or repository models/)")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    print(f"Loss weight directory: {output}", flush=True)
    for filename, sources in WEIGHTS.items():
        download_file(output / filename, sources)
    print("VGG16 and DISTS weights are ready.", flush=True)


if __name__ == "__main__":
    main()
