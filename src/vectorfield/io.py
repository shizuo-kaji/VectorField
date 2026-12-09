"""Portable reads and writes of planar velocity samples in physical coordinates."""

from __future__ import annotations

import csv
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .core import Grid2D, VectorField2D

_COLUMNS = ("x", "y", "u", "v")
_GRID_HEADER = "# vectorfield-grid-v1 "


def read_field_csv(path, *, columns=_COLUMNS, grid: Grid2D | None = None) -> VectorField2D:
    """Read a complete rectilinear table, accepting arbitrary row order.

    Pass four column names for a headered CSV or four zero-based indices for
    a headerless CSV. Their order in this argument always denotes (x,y,u,v).
    The optional grid supplies known periods and wall semantics and verifies
    the coordinates. Files from write_field_csv carry these semantics.
    """
    columns = tuple(columns)
    if len(columns) != 4 or len(set(columns)) != 4:
        raise ValueError("columns must select four distinct columns in x, y, u, v order.")
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        first = stream.readline()
        geometry = None
        if first.startswith(_GRID_HEADER):
            geometry = json.loads(first[len(_GRID_HEADER) :])
            if not isinstance(geometry, dict) or set(geometry) != {"periods", "boundary"}:
                raise ValueError("Invalid grid metadata in CSV header.")
        else:
            stream.seek(0)
        if all(isinstance(c, str) for c in columns):
            header = [name.strip() for name in next(csv.reader(stream), [])]
            if any(header.count(name) != 1 for name in columns):
                raise ValueError(
                    "Each requested column name must appear exactly once in the CSV header."
                )
            select = [header.index(name) for name in columns]
        elif all(type(c) is int and c >= 0 for c in columns):
            select = columns
        else:
            raise ValueError("Use four column names, or nonnegative indices for a headerless CSV.")
        table = np.loadtxt(stream, delimiter=",", usecols=select, ndmin=2, quotechar='"')

    if not len(table) or not np.isfinite(table).all():
        raise ValueError("The CSV must contain finite coordinates and velocity samples.")
    x, i = np.unique(table[:, 0], return_inverse=True)
    y, j = np.unique(table[:, 1], return_inverse=True)
    if len(x) * len(y) != len(table):
        raise ValueError("Expected one row per coordinate pair on a complete rectilinear grid.")
    flat = j * len(x) + i
    if not np.all(np.bincount(flat, minlength=len(table)) == 1):
        raise ValueError("Duplicate or missing coordinate pair in rectilinear grid.")
    if grid is None:
        grid = Grid2D(x, y, **(geometry or {}))
    else:
        if not (np.array_equal(x, grid.x) and np.array_equal(y, grid.y)):
            raise ValueError("CSV coordinates disagree with the supplied grid.")
        if geometry is not None and geometry != {
            "periods": list(grid.periods),
            "boundary": grid.boundary,
        }:
            raise ValueError("CSV boundary or periods disagree with the supplied grid.")
    values = np.empty((len(table), 2))
    values[flat] = table[:, 2:]
    return VectorField2D(values.reshape(*grid.shape, 2), grid=grid)


def write_field_csv(path, field: VectorField2D) -> None:
    """Write x,y,u,v with 17 significant digits in ascending y, then x order.

    A periodic or no-flux grid adds a JSON comment before the column names.
    Cropped nonperiodic fields are ordinary CSV files with a single header.
    """
    destination = Path(path)
    grid = field.grid
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "field.csv"
        with stage.open("w", encoding="utf-8", newline="") as stream:
            if any(grid.periods) or grid.boundary != "cropped":
                geometry = {"periods": grid.periods, "boundary": grid.boundary}
                stream.write(_GRID_HEADER + json.dumps(geometry, separators=(",", ":")) + "\n")
            stream.write("x,y,u,v\n")
            ny, nx = grid.shape
            rows = max(1, 32768 // nx)
            for j in range(0, ny, rows):
                block = slice(j, min(j + rows, ny))
                xx, yy = np.meshgrid(grid.x, grid.y[block])
                values = np.column_stack(
                    (xx.ravel(), yy.ravel(), field.u[block].ravel(), field.v[block].ravel())
                )
                np.savetxt(stream, values, delimiter=",", fmt="%.17g")
        os.replace(stage, destination)


def _component_files(u_path, v_path, dtype):
    if not isinstance(dtype, str) or dtype not in ("<f4", ">f4", "<f8", ">f8"):
        raise ValueError("dtype must explicitly specify <f4, >f4, <f8 or >f8.")
    u, v = Path(u_path), Path(v_path)
    if u.resolve() == v.resolve() or (u.is_file() and v.is_file() and u.samefile(v)):
        raise ValueError("Use distinct files for the u and v components.")
    return u, v, np.dtype(dtype)


def read_raw_components(u_path, v_path, *, grid: Grid2D, dtype: str) -> VectorField2D:
    """Read headerless per-component files, x varying fastest, with an explicit byte order."""
    u_file, v_file, dt = _component_files(u_path, v_path, dtype)
    expected = int(np.prod(grid.shape)) * dt.itemsize
    components = []
    for path in (u_file, v_file):
        if path.stat().st_size != expected:
            raise ValueError(
                f"{path.name}: expected exactly {expected} bytes for the supplied grid and dtype."
            )
        components.append(np.fromfile(path, dtype=dt).reshape(grid.shape))
    return VectorField2D(*components, grid=grid)


def write_raw_components(u_path, v_path, field: VectorField2D, *, dtype: str) -> None:
    """Write headerless C-order floating-point components for an externally specified grid.

    Both files are prepared before replacing either destination. The first
    component is restored if replacement of the second destination fails.
    """
    u_file, v_file, dt = _component_files(u_path, v_path, dtype)
    # Stage on each target filesystem so a final rename stays on that filesystem.
    with (
        TemporaryDirectory(dir=u_file.parent) as u_tmp,
        TemporaryDirectory(dir=v_file.parent) as v_tmp,
    ):
        stage_u, stage_v = Path(u_tmp) / "new", Path(v_tmp) / "new"
        for values, path in ((field.u, stage_u), (field.v, stage_v)):
            with np.errstate(over="ignore"):
                converted = values.astype(dt, copy=False)
            if not np.isfinite(converted).all():
                raise ValueError(f"Velocity exceeds the range of {dtype}.")
            converted.tofile(path)
        backup = Path(u_tmp) / "previous"
        had_u = u_file.is_file()
        if had_u:
            shutil.copy2(u_file, backup)
        os.replace(stage_u, u_file)
        try:
            os.replace(stage_v, v_file)
        except OSError:
            if had_u:
                os.replace(backup, u_file)
            else:
                u_file.unlink()
            raise
