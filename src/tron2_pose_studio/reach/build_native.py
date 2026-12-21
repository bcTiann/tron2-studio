"""Build the optional offline scanner using the current Python's MuJoCo."""

import subprocess
import sys
from pathlib import Path

import mujoco


def build(output):
    root = Path(mujoco.__file__).resolve().parent
    mac = sys.platform == "darwin"
    (lib,) = root.glob("libmujoco.*.dylib" if mac else "libmujoco.so.*")
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-dynamiclib" if mac else "-shared",
            "-I",
            str(root / "include"),
            str(Path(__file__).with_name("scan_kernel.cc")),
            str(lib),
            f"-Wl,-rpath,{root}",
            "-o",
            str(output),
        ],
        check=True,
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]))
