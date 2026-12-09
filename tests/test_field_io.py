import runpy
from pathlib import Path

import numpy as np
import pytest

from vectorfield import (
    Grid2D,
    VectorField2D,
    read_field_csv,
    read_raw_components,
    write_field_csv,
    write_raw_components,
)


def test_csv_reconstructs_shuffled_grid_and_selects_columns(tmp_path):
    path = tmp_path / "observations.csv"
    path.write_text("v,longitude,u,latitude\n20,1,4,-2\n30,8,9,2\n40,1,6,2\n10,8,7,-2\n")
    field = read_field_csv(path, columns=("longitude", "latitude", "u", "v"))
    np.testing.assert_array_equal(field.grid.x, [1, 8])
    np.testing.assert_array_equal(field.grid.y, [-2, 2])
    np.testing.assert_array_equal(field.u, [[4, 7], [6, 9]])
    np.testing.assert_array_equal(field.v, [[20, 10], [40, 30]])


def test_csv_with_periodic_and_no_flux_metadata_roundtrips(tmp_path):
    grid = Grid2D([2, 2.7, 3.1], [-2, 1.3, 4], periods=(2, None), boundary="no_flux")
    data = np.random.default_rng(0).normal(size=(*grid.shape, 2))
    data[[0, -1], :, 1] = 0
    field = VectorField2D(data, grid=grid)
    path = tmp_path / "field.csv"
    write_field_csv(path, field)
    restored = read_field_csv(path)
    assert restored.grid.periods == grid.periods and restored.grid.boundary == "no_flux"
    np.testing.assert_array_equal(restored.grid.x, grid.x)
    np.testing.assert_array_equal(restored.grid.y, grid.y)
    np.testing.assert_array_equal(restored.values, field.values)
    with pytest.raises(ValueError, match="boundary or periods"):
        read_field_csv(path, grid=Grid2D(grid.x, grid.y))


@pytest.mark.parametrize(
    "rows",
    [
        "0,0,1,0\n1,0,2,0\n1,0,3,0\n1,1,4,0\n",  # Duplicate, one missing.
        "0,0,1,0\n1,0,2,0\n1,1,3,0\n",  # Incomplete rectangle.
        "0,0,1,0\n1,0,nan,0\n0,1,3,0\n1,1,4,0\n",
    ],
)
def test_csv_rejects_ambiguous_or_invalid_grid(tmp_path, rows):
    path = tmp_path / "failed.csv"
    path.write_text(rows)
    with pytest.raises(ValueError):
        read_field_csv(path, columns=(0, 1, 2, 3))


@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8"])
def test_raw_roundtrip_bytes_and_csv_transfer(tmp_path, dtype):
    u, v = tmp_path / "u.raw", tmp_path / "v.raw"
    csv_path = tmp_path / "portable.csv"
    grid = Grid2D([0, 0.2, 0.7, 2], [-1, 3])
    values = np.random.default_rng(42).normal(size=(*grid.shape, 2))
    field = VectorField2D(values, grid=grid)
    write_raw_components(u, v, field, dtype=dtype)
    assert u.read_bytes() == values[..., 0].astype(dtype).tobytes()
    assert v.read_bytes() == values[..., 1].astype(dtype).tobytes()
    loaded = read_raw_components(u, v, grid=grid, dtype=dtype)
    write_field_csv(csv_path, loaded)
    restored = read_field_csv(csv_path)
    np.testing.assert_array_equal(restored.values, values.astype(dtype))
    np.testing.assert_array_equal(restored.grid.x, grid.x)
    np.testing.assert_array_equal(restored.grid.y, grid.y)


def test_raw_short_file_alias_and_ambiguous_dtype_rejected(tmp_path):
    path = tmp_path / "u.raw"
    other = tmp_path / "v.raw"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="expected exactly"):
        read_raw_components(path, other, grid=Grid2D([1, 2], [1, 2]), dtype="<f8")
    with pytest.raises(ValueError, match="distinct"):
        read_raw_components(path, path, grid=Grid2D([1, 2], [1, 2]), dtype="<f8")
    with pytest.raises(ValueError, match="dtype"):
        read_raw_components(path, other, grid=Grid2D([1, 2], [1, 2]), dtype="float64")


def test_failed_second_component_preserves_original_pair(tmp_path, monkeypatch):
    from vectorfield import io

    u, v = tmp_path / "u.raw", tmp_path / "v.raw"
    u.write_bytes(b"original u")
    v.write_bytes(b"original v")
    replace = io.os.replace

    def fail_on_v(source, target):
        if target == v:
            raise OSError("busy destination")
        replace(source, target)

    monkeypatch.setattr(io.os, "replace", fail_on_v)
    with pytest.raises(OSError, match="busy destination"):
        write_raw_components(u, v, VectorField2D(np.zeros((2, 2, 2))), dtype="<f8")
    assert u.read_bytes() == b"original u"
    assert v.read_bytes() == b"original v"


def test_bundled_fields_reproduce_from_analytic_generator(tmp_path):
    examples = Path(__file__).resolve().parents[1] / "examples"
    generate = runpy.run_path(str(examples / "generate_synthetic_fields.py"))["generate_samples"]
    generate(tmp_path)
    for name, shape in [("synthetic_vortex", (33, 65)), ("synthetic_wake", (17, 33))]:
        bundled = read_field_csv(examples / "data" / f"{name}.csv")
        generated = read_field_csv(tmp_path / f"{name}.csv")
        assert bundled.shape == shape
        np.testing.assert_allclose(bundled.grid.x, generated.grid.x)
        np.testing.assert_allclose(bundled.grid.y, generated.grid.y)
        np.testing.assert_allclose(bundled.values, generated.values, atol=1e-14, rtol=1e-13)
