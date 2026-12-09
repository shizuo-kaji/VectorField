import numpy as np
from matplotlib import pyplot as plt

from vectorfield import VectorField2D, plot_scalar_field, plot_vector_field


def test_masked_scalar_samples_remain_missing_in_display() -> None:
    fig, ax = plt.subplots()
    values = np.ma.array([[1, 2], [3, 4]], mask=[[0, 1], [0, 0]])
    plot_scalar_field(values, ax=ax, levels=None, colorbar=False)
    displayed = ax.collections[0].get_array().reshape(values.shape)
    np.testing.assert_array_equal(np.ma.getmaskarray(displayed), values.mask)
    plt.close(fig)


def test_plot_scalar_field_returns_axis_and_sets_title() -> None:
    fig, ax = plt.subplots()
    field = np.arange(12.0).reshape(3, 4)

    returned_ax = plot_scalar_field(field, ax=ax, title="Scalar")

    assert returned_ax is ax
    assert ax.get_title() == "Scalar"
    plt.close(fig)


def test_plot_vector_field_returns_axis_for_streamplot() -> None:
    fig, ax = plt.subplots()
    x_grid, y_grid = np.meshgrid(np.linspace(-1.0, 1.0, 6), np.linspace(-1.0, 1.0, 5))
    vector = VectorField2D.from_potential(x_grid**2 + y_grid**2, kind="gradient")

    returned_ax = plot_vector_field(vector, x=x_grid, y=y_grid, ax=ax, title="Vector")

    assert returned_ax is ax
    assert ax.get_title() == "Vector"
    plt.close(fig)


def test_plot_vector_field_accepts_square_coordinate_grids() -> None:
    fig, ax = plt.subplots()
    x_grid, y_grid = np.meshgrid(np.linspace(-1.0, 1.0, 6), np.linspace(-1.0, 1.0, 6))
    vector = VectorField2D.from_potential(x_grid**2 + y_grid**2, kind="gradient")

    returned_ax = plot_vector_field(vector, x=x_grid, y=y_grid, ax=ax, title="Square grid")

    assert returned_ax is ax
    assert ax.get_title() == "Square grid"
    plt.close(fig)


def test_plot_vector_field_returns_axis_for_quiver() -> None:
    fig, ax = plt.subplots()
    vector = VectorField2D(np.ones((30, 30)), np.zeros((30, 30)))

    returned_ax = plot_vector_field(vector, ax=ax, quiver=True)

    assert returned_ax is ax
    plt.close(fig)


def test_scalar_colors_follow_physical_coordinates_on_irregular_grid() -> None:
    from vectorfield.core import Grid2D

    grid = Grid2D([11, 12, 15, 19], [-5, -3, 2])
    scalar = 2 * grid.x[None, :] + grid.y[:, None]
    fig, ax = plt.subplots()
    plot_scalar_field(scalar, grid=grid, ax=ax, colorbar=False, levels=None)

    mesh = ax.collections[0]
    np.testing.assert_array_equal(np.asarray(mesh.get_array()).reshape(grid.shape), scalar)
    np.testing.assert_allclose(mesh.get_coordinates()[0, :, 0], [10.5, 11.5, 13.5, 17, 21])
    np.testing.assert_allclose(mesh.get_coordinates()[:, 0, 1], [-6, -4, -0.5, 4.5])
    np.testing.assert_array_equal(ax.get_xlim(), [11, 19])
    np.testing.assert_array_equal(ax.get_ylim(), [-5, 2])
    assert len(fig.axes) == 1
    plt.close(fig)


def test_quiver_uses_bounded_native_samples_and_physical_directions() -> None:
    from vectorfield.core import Grid2D

    grid = Grid2D(np.geomspace(1, 32, 100), np.linspace(2, 4, 11))
    u, v = np.meshgrid(grid.x, grid.y)
    field = VectorField2D.from_array(np.stack([u, v], axis=-1), grid=grid)
    fig, ax = plt.subplots()
    plot_vector_field(field, quiver=True, max_arrows=6, colorbar=False, ax=ax)
    arrows = ax.collections[0]
    assert len(arrows.U) == 36
    np.testing.assert_allclose(arrows.U, arrows.X)
    np.testing.assert_allclose(arrows.V, arrows.Y)
    np.testing.assert_array_equal(np.unique(arrows.X)[[0, -1]], [1, 32])
    plt.close(fig)


def test_streamlines_resample_bilinear_field_on_irregular_periodic_axis(monkeypatch) -> None:
    from vectorfield.core import Grid2D

    grid = Grid2D([10, 10.5, 12], [-1, 0.5, 2], periods=(4, None))
    x, y = np.meshgrid(grid.x, grid.y)
    field = VectorField2D.from_array(np.stack([x + y, 0 * x], axis=-1), grid=grid)
    fig, ax = plt.subplots()
    actual = ax.streamplot

    def inspect(x, y, u, v, **kwargs):
        np.testing.assert_allclose(x, [10, 11, 12, 13, 14])
        np.testing.assert_allclose(y, [-1, 0.5, 2])
        np.testing.assert_allclose(u, np.array([10, 11, 12, 11, 10]) + y[:, None])
        np.testing.assert_array_equal(v, np.zeros((3, 5)))
        return actual(x, y, u, v, **kwargs)

    monkeypatch.setattr(ax, "streamplot", inspect)
    plot_vector_field(field, stream_shape=(3, 5), colorbar=False, ax=ax)
    np.testing.assert_allclose(ax.get_xlim(), [10, 14])
    plt.close(fig)


def test_separatrix_overlay_wraps_periodic_paths_and_preserves_connection_status() -> None:
    from vectorfield.plotting import plot_separatrices
    from vectorfield.topology.separatrix import Branch, Extraction, SaddleConnection
    from vectorfield.topology.velocity_grid import Equilibrium

    points = ((11.8, 1), (12.2, 2))
    edge = SaddleConnection(0, 0, 0, 0, "homoclinic", (1, 0), 0.0, points)
    good = Branch(0, "unstable", 0, "connected", "reciprocal", 0, 0, points)
    other = Branch(0, "stable", 1, "unresolved", "length_limit", None, None,
                   ((11.8, 1), (11.7, 1.5)))
    extraction = Extraction(
        (Equilibrium(points[0], "saddle"),), (good, other), (edge,), {},
        {"bounds": ((10, 12), (0, 3)), "periods": (2, None)},
    )
    fig, ax = plt.subplots()
    plot_separatrices(extraction, ax=ax)
    by_label = {artist.get_label(): artist for artist in ax.collections}
    assert set(by_label) == {"Connection", "Stable branch", "Saddle"}
    np.testing.assert_allclose(by_label["Connection"].get_segments(), [
        [[11.8, 1], [12, 1.5]], [[10, 1.5], [10.2, 2]]
    ])
    assert len(by_label["Stable branch"].get_segments()) == 1
    np.testing.assert_allclose(by_label["Saddle"].get_offsets(), [[11.8, 1]])
    plt.close(fig)


def test_persistence_diagram_distinguishes_infinite_and_finite_deaths() -> None:
    from vectorfield.plotting import plot_persistence_diagram
    from vectorfield.topology.persistence import lower_star_h0

    result = lower_star_h0([0, 3, 1], [(0, 1), (1, 2)])
    fig, ax = plt.subplots()
    plot_persistence_diagram(result, ax=ax)
    finite, essential = ax.collections
    np.testing.assert_allclose(finite.get_offsets(), [[1, 3]])
    assert essential.get_label() == "Essential (infinite death)"
    assert essential.get_offset_transform() == ax.get_xaxis_transform()
    np.testing.assert_allclose(essential.get_offsets(), [[0, 1]])
    plt.close(fig)
