import numpy as np
import pytest

from vectorfield import Grid2D, semidiscrete_transport


def test_uniform_target_masses_split_the_rectangle_at_known_position():
    grid = Grid2D([1, 1.3, 3], [-2, -1])
    sites = [[1, -1.5], [3, -1.5]]
    result = semidiscrete_transport(grid, sites, masses=[1, 3])
    np.testing.assert_allclose(result.centroids, [[1.25, -1.5], [2.25, -1.5]])
    np.testing.assert_allclose(result.masses, [0.25, 0.75])
    np.testing.assert_allclose(result.site_to_centroid, [[0.25, 0], [-0.75, 0]])
    assert result.squared_cost == pytest.approx(2 / 3)
    assert max(result.cells[0][:, 0]) == pytest.approx(1.5)
    np.testing.assert_allclose(
        result.displacements([[1.4, -1], [1.6, -1]]), [[-0.4, -0.5], [1.4, -0.5]]
    )
    with pytest.raises(ValueError, match="outside"):
        result.displacements([1, 0])


def test_piecewise_density_diagonal_cut_integrates_mass_centroid_and_cost():
    grid = Grid2D([0, 0.5, 1], [0, 0.5, 1])
    # Equal diagonal half-triangles by x/y exchange in each nonempty square.
    # Density ratio 1:3 gives conditional centroids from the two triangle centroids.
    result = semidiscrete_transport(grid, [[1, 0], [0, 1]], density=[[1, 0], [0, 3]])
    np.testing.assert_allclose(result.masses, [0.5, 0.5])
    x, y = 1 / 3 + 3 / 8, 1 / 6 + 3 / 8
    np.testing.assert_allclose(result.centroids, [[x, y], [y, x]])
    assert result.squared_cost == pytest.approx((1 / 6 + 3 * (7 / 6)) / 4 + 1 - 2 * x)


def test_remote_target_translation_preserves_unequal_mass_cells_and_queries():
    grid = Grid2D([0, 1], [0, 1])
    target = [[0, 1e8], [1, 1e8]]
    result = semidiscrete_transport(grid, target, masses=[1, 3])
    np.testing.assert_allclose(result.centroids, [[0.125, 0.5], [0.625, 0.5]])
    np.testing.assert_allclose(result.displacements(result.centroids) + result.centroids, target)
    assert result.max_mass_error < 1e-7


def test_lifted_hull_and_nonuniform_source_conserve_probability_and_first_moment():
    rng = np.random.default_rng(17)
    sites = rng.uniform(0.05, 0.95, (18, 2))
    grid = Grid2D([0, 0.2, 1], [0, 0.7, 1])
    source = [[3, 1], [2, 0]]
    masses = np.arange(1, 19)
    result = semidiscrete_transport(grid, sites, masses=masses, density=source)
    world = semidiscrete_transport(grid, [[0, 0]], density=source)
    np.testing.assert_allclose(result.masses, masses / masses.sum(), atol=1e-7)
    np.testing.assert_allclose(result.masses @ result.centroids, world.centroids[0], atol=1e-12)
    # Every weighted cell centroid is mapped back to its site for this convex domain.
    np.testing.assert_allclose(result.displacements(result.centroids), -result.site_to_centroid)
    with pytest.raises(RuntimeError, match="mass error"):
        semidiscrete_transport(grid, sites, masses=masses, max_iterations=1)


@pytest.mark.parametrize(
    "sites, kw",
    [
        ([[0, 0], [0, 0]], {}),
        ([[0, np.nan]], {}),
        ([[0, 0]], {"masses": [0]}),
        ([[0, 0]], {"density": [[-1]]}),
        ([[0, 0]], {"density": [[0, 1]]}),
    ],
)
def test_undefined_measures_are_rejected(sites, kw):
    with pytest.raises(ValueError):
        semidiscrete_transport(Grid2D([0, 1], [0, 1]), sites, **kw)
