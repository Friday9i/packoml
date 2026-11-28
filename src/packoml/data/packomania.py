"""Packomania cci coordinate and scalar table downloader, parser, and cache."""

from __future__ import annotations

import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np

CCI_BASE = "https://www.packomania.com/cci/txt"
COORDS_ARCHIVE = f"{CCI_BASE}/cci_coords.tar.gz"
SCALAR_TABLES = (
    "radius",
    "distance",
    "ratio",
    "density",
    "contacts",
    "loose",
    "boundary",
    "core",
    "symmetry",
    "author",
    "records",
)


@dataclass(frozen=True)
class CciRecord:
    """One Packomania cci configuration."""

    n: int
    x: np.ndarray  # (N, 2) float64
    r: float


def _download(url: str, dest: Path, timeout: float = 120.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    with urlopen(url, timeout=timeout) as resp:
        data = resp.read()
    dest.write_bytes(data)


def parse_cci_file(path: Path | str, n_expected: int | None = None) -> CciRecord:
    """Parse cci{N}.txt: header lines then ``index x y r`` per circle."""
    path = Path(path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    data_rows: list[tuple[float, float, float]] = []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 4:
            continue
        x, y, r = float(parts[1]), float(parts[2]), float(parts[3])
        data_rows.append((x, y, r))
    if not data_rows:
        raise ValueError(f"no coordinate rows in {path}")
    xs = np.array([t[0] for t in data_rows], dtype=np.float64)
    ys = np.array([t[1] for t in data_rows], dtype=np.float64)
    rs = np.array([t[2] for t in data_rows], dtype=np.float64)
    r_med = float(np.median(rs))
    if np.max(np.abs(rs - r_med)) > 1e-9:
        r_med = float(rs[0])
    n = len(data_rows)
    if n_expected is not None and n != n_expected:
        raise ValueError(f"{path}: expected N={n_expected}, got N={n}")
    x = np.stack([xs, ys], axis=1)
    return CciRecord(n=n, x=x, r=r_med)


def parse_scalar_table(path: Path | str, value_type: type = float) -> dict[int, Any]:
    """Parse ``N\\tvalue`` scalar tables from Packomania."""
    out: dict[int, Any] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            parts = line.split()
        if len(parts) < 2:
            continue
        n = int(parts[0])
        val = parts[1]
        if value_type is float:
            out[n] = float(val)
        elif value_type is int:
            out[n] = int(float(val))
        else:
            out[n] = val
    return out


class PackomaniaCache:
    """Local cache under ``root`` for cci coords and scalar tables."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.coords_dir = self.root / "cci_coords"
        self.tables_dir = self.root / "tables"
        self.meta_path = self.root / "cache_meta.json"

    def ensure_coords_archive(self, force: bool = False) -> Path:
        arc = self.root / "cci_coords.tar.gz"
        if force and arc.exists():
            arc.unlink()
        _download(COORDS_ARCHIVE, arc)
        if not self.coords_dir.exists() or not any(self.coords_dir.glob("cci*.txt")):
            self.coords_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(arc, "r:gz") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    name = Path(member.name).name
                    if not re.match(r"cci\d+\.txt$", name):
                        continue
                    f = tf.extractfile(member)
                    if f is None:
                        continue
                    (self.coords_dir / name).write_bytes(f.read())
        return self.coords_dir

    def ensure_scalar_tables(self, tables: tuple[str, ...] = SCALAR_TABLES) -> None:
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        for name in tables:
            dest = self.tables_dir / f"{name}.txt"
            if dest.exists():
                continue
            try:
                _download(f"{CCI_BASE}/{name}.txt", dest)
            except (HTTPError, URLError):
                pass

    def list_available_n(self) -> list[int]:
        if not self.coords_dir.exists():
            return []
        ns = []
        for p in self.coords_dir.glob("cci*.txt"):
            m = re.search(r"cci(\d+)\.txt$", p.name)
            if m:
                ns.append(int(m.group(1)))
        return sorted(ns)

    def load_record(self, n: int) -> CciRecord:
        path = self.coords_dir / f"cci{n}.txt"
        if not path.exists():
            raise FileNotFoundError(path)
        return parse_cci_file(path, n_expected=n)

    def load_radius_table(self) -> dict[int, float]:
        path = self.tables_dir / "radius.txt"
        if not path.exists():
            self.ensure_scalar_tables(("radius",))
        if not path.exists():
            return {}
        return parse_scalar_table(path, float)

    def load_symmetry_table(self) -> dict[int, str]:
        path = self.tables_dir / "symmetry.txt"
        if path.exists():
            return parse_scalar_table(path, value_type=str)
        return {}

    def save_meta(self, extra: dict[str, Any] | None = None) -> None:
        meta = {
            "coord_files": len(self.list_available_n()),
            "coord_dir": str(self.coords_dir),
        }
        if extra:
            meta.update(extra)
        self.meta_path.write_text(json.dumps(meta, indent=2))