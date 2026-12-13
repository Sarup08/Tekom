#!/usr/bin/env python3
"""
Package release for tekom
Usage: ./scripts/package_release.py [version] [output_dir]
"""

import os
import sys
import argparse
import subprocess
import shutil
from pathlib import Path

def package_release(version: str, output_dir: str):
    """Package a release.

    Builds a clean tree under <output_dir>/build (Release, packaging
    enabled), then runs cpack there for BOTH the binary and the source
    archives (TGZ/ZIP — the verified generators, ADR 0023). NOTE: the
    artifact version comes from project() in CMakeLists.txt; the
    `version` argument is informational.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parent.parent
    build_dir = output_path / "build"

    print(f"Packaging tekom v{version}")
    print(f"Output directory: {output_path}")

    # Build release (clean tree under the output dir, packaging ON so
    # cpack has generators).
    subprocess.run(["cmake", "-S", str(repo_root), "-B", str(build_dir),
                    "-DCMAKE_BUILD_TYPE=Release", "-DENABLE_PACKAGING=ON"],
                   check=True)
    subprocess.run(["cmake", "--build", str(build_dir),
                    "--parallel", str(os.cpu_count() or 4)], check=True)

    # Package: binary archives, then the source archive.
    subprocess.run(["cpack"], cwd=build_dir, check=True)
    subprocess.run(["cpack", "--config", "CPackSourceConfig.cmake"],
                   cwd=build_dir, check=True)

    print(f"Release packaged in: {build_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Package tekom release")
    parser.add_argument("version", help="Version to package")
    parser.add_argument("output_dir", nargs="?", default="release")
    args = parser.parse_args()

    package_release(args.version, args.output_dir)
