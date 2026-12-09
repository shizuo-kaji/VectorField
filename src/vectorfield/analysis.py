"""Prepare a grid once, then run the chosen scalar or velocity topology analysis."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
import numpy.typing as npt

from .core import Grid2D, VectorField2D
from .topology.band_connectivity import RawBandConnectivity
from .topology.domain import RectilinearMesh
from .topology.measured_pcot import (
    MeasuredReebGraph,
    MeasureNetwork,
    VelocityMeasuredPCOT,
    build_measured_reeb_graph,
    domain_from_grid,
    measured_pcot_from_velocity,
    raw_graph_to_measure_network,
    reeb_to_measure_network,
)
from .topology.persistence import (
    H0Result,
    _finite_heights,
    _lower_star_sweep,
    _neighbors_from_edges,
)
from .topology.planar_cot import PlanarNode
from .topology.planar_diagram import decode_planar_diagram
from .topology.reeb_order import FiniteReebPoset, discrete_reeb_poset
from .topology.separatrix import Extraction, extract_saddle_connections
from .topology.separatrix_diagram import planar_diagram_from_connections
from .topology.velocity_grid import Equilibrium, VelocityGrid


def _mesh(grid: Grid2D) -> RectilinearMesh:
    return RectilinearMesh(
        grid.x, grid.y, tuple(p is not None for p in grid.periods), grid.periods, grid.boundary
    )


@dataclass(frozen=True)
class ScalarTopology:
    """A reusable connectivity model for scalar samples on a Grid2D.

    Four- and eight-neighbor graphs use the original samples. The PL options
    select the edges of an explicitly triangulated grid. All use row-major
    vertex indexing. Preparing the graph does not compute any invariants.
    """

    grid: Grid2D
    adjacency: Literal["axial", "eight", "pl-main", "pl-anti"]

    def __post_init__(self):
        if self.adjacency not in ("axial", "eight", "pl-main", "pl-anti"):
            raise ValueError("choose adjacency from axial, eight, pl-main or pl-anti")

    @cached_property
    def edges(self) -> tuple[tuple[int, int], ...]:
        return tuple(_mesh(self.grid).iter_edges(self.adjacency))

    @cached_property
    def _h0_neighbors(self) -> tuple[tuple[int, ...], ...]:
        # An H0-only time series needs neighbor rows but no materialized edges.
        ny, nx = self.grid.shape
        return _neighbors_from_edges(ny * nx, _mesh(self.grid).iter_edges(self.adjacency))

    def _samples(self, values):
        # Preserve mixed Python int/Fraction/float inputs, even above 2**53.
        raw = values if isinstance(values, np.ndarray) else np.ma.asarray(values, dtype=object)
        if np.ma.is_masked(raw):
            raise ValueError("scalar topology requires an observation at every grid vertex")
        data = np.asarray(raw)
        if data.shape != self.grid.shape:
            raise ValueError(f"scalar samples must have grid shape {self.grid.shape}")
        samples = data.ravel().tolist()
        if data.dtype.kind == "O":
            return [v.item() if isinstance(v, np.generic) else v for v in samples]
        return samples

    def persistence(self, values: npt.ArrayLike) -> H0Result:
        """Lower-star H0 with plateau merge events; reuse neighbor rows across frames."""
        heights = _finite_heights(self._samples(values))
        return _lower_star_sweep(heights, self._h0_neighbors)

    def reeb_order(self, values: npt.ArrayLike, *, max_vertices: int = 128) -> FiniteReebPoset:
        """Finite Reeb order on the chosen graph, preserving integer and rational heights."""
        if self.grid.shape[0] * self.grid.shape[1] > max_vertices:
            raise ValueError(f"reference implementation supports at most {max_vertices} vertices")
        return discrete_reeb_poset(self._samples(values), self.edges, max_vertices=max_vertices)

    def bands(self, values: npt.ArrayLike) -> RawBandConnectivity:
        """Prepare exact open-band connectivity queries for one frame."""
        return RawBandConnectivity(tuple(self._samples(values)), self.edges)

    def measured_pcot(
        self,
        values: npt.ArrayLike,
        *,
        weights: Literal["area", "uniform"] = "area",
        orientation: int = 1,
    ) -> MeasuredReebGraph:
        """Build the exact area-equipped PL Measured Reeb Graph on this Grid2D.

        Requires a triangulated PL adjacency ('pl-main' or 'pl-anti'). For raw
        non-interpolated adjacencies ('axial' or 'eight'), use `measure_network()`.
        """
        samples = np.asarray(self._samples(values), dtype=float)
        dom = domain_from_grid(
            self.grid, adjacency=self.adjacency, weights=weights, orientation=orientation
        )
        return build_measured_reeb_graph(dom, samples)

    def measure_network(
        self,
        values: npt.ArrayLike,
        *,
        weights: Literal["area", "uniform"] = "area",
        arc_bins: int = 4,
        min_excess_volume: float = 0.0,
        max_arcs: int | None = None,
        orientation: int = 1,
    ) -> MeasureNetwork:
        """Return the canonical MeasureNetwork (R_f, w_f, nu_f, h_tilde, beta).

        Uses the compressed Measured Reeb Graph for PL adjacencies, and the exact
        raw vertex band-span network for non-interpolated 'axial'/'eight' graphs.
        """
        samples = np.asarray(self._samples(values), dtype=float)
        dom = domain_from_grid(
            self.grid, adjacency=self.adjacency, weights=weights, orientation=orientation
        )
        if self.adjacency in ("pl-main", "pl-anti"):
            rg = build_measured_reeb_graph(dom, samples)
            if min_excess_volume > 0.0 or (max_arcs is not None and len(rg.arcs) > max_arcs):
                rg, _ = rg.coarsen(min_excess_volume=min_excess_volume, max_arcs=max_arcs)
            return reeb_to_measure_network(rg, arc_bins=arc_bins)
        return raw_graph_to_measure_network(dom, samples)


class VelocityTopology:
    """Analyze an immutable snapshot of the piecewise-bilinear velocity model.

    Construction records the grid and velocities. Equilibria and default
    separatrix traces are cached on first use. Trace lengths use the grid's
    physical coordinate units.
    """

    def __init__(self, field: VectorField2D):
        self._field = field
        self._model = VelocityGrid(_mesh(field.grid), field.u.reshape(-1), field.v.reshape(-1))

    @property
    def model(self) -> VelocityGrid:
        """Underlying velocity model for explicit low-level topology operations."""
        return self._model

    def equilibria(self) -> tuple[Equilibrium, ...]:
        return self.model.equilibria()

    @cached_property
    def _default_connections(self) -> Extraction:
        return extract_saddle_connections(self.model)

    def connections(self, **trace_options) -> Extraction:
        """Trace stable and unstable branches and test reciprocal matches."""
        if trace_options:
            return extract_saddle_connections(self.model, **trace_options)
        return self._default_connections

    def planar_cot(self, *, domain: str = "auto", **trace_options) -> PlanarNode:
        """Decode an enclosed disk family or raise ValueError with the failed condition.

        In auto mode the enclosure is checked. With domain="open_disk" the
        caller supplies the assumption of a regular outer band.
        """
        diagram = planar_diagram_from_connections(
            self.model, self.connections(**trace_options), domain=domain
        )
        return decode_planar_diagram(diagram)

    def measured_pcot(
        self,
        *,
        method: Literal["auto", "fft_hhd", "natural_hhd", "least_squares"] = "auto",
        adjacency: Literal["pl-main", "pl-anti"] = "pl-main",
        weights: Literal["area", "uniform"] = "area",
        orientation: int = 1,
    ) -> VelocityMeasuredPCOT:
        """Extract a MeasuredReebGraph from the velocity snapshot's stream function,
        retaining explicit HHD / L2-projection energy ratios as provenance."""
        return measured_pcot_from_velocity(
            self._field,
            method=method,
            adjacency=adjacency,
            weights=weights,
            orientation=orientation,
        )
