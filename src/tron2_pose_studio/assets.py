"""Upstream DACH geometry, verified before use. No downloads at import time."""

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

DATA = Path(__file__).parent / "data"
COMMIT = "9939c22e69d27653ec0ba8a505859a2903dd1a71"
URL = f"https://raw.githubusercontent.com/limxdynamics/tron2-robot-description/{COMMIT}/tron2a/DACH_TRON2A"
CACHE = Path.home() / ".cache" / "tron2-pose-studio" / COMMIT


def verify(data, size, digest, name):
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Model checksum mismatch: {name}. Use a clean model directory.")


def full_model(directory: Path, *, fetch=False):
    manifest = json.loads((DATA / "assets.json").read_text())

    def ensure(name):
        size, digest = manifest[name]
        target = directory / name
        if target.is_file():
            verify(target.read_bytes(), size, digest, name)
            return
        if not fetch:
            raise FileNotFoundError(f"Missing {target}. Run tron2-studio --fetch-model first.")
        for attempt in range(3):
            try:
                with urlopen(f"{URL}/{name}", timeout=35) as response:
                    blob = response.read(size + 1)
                break
            except OSError as err:
                if attempt == 2:
                    raise OSError(f"Cannot download {name}. Retry or supply --model-dir. {err}") from err
                time.sleep(attempt + 1)
        verify(blob, size, digest, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(blob)
        try:
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(ensure, manifest))
    return directory / "urdf/robot_grasper.urdf", directory / "xml/robot_grasper.xml"
