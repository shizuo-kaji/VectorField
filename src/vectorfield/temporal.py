"""Ordered velocity snapshots on a common physical grid."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from .core import Grid2D, VectorField2D, _axis, _bilinear, _real_array, _real_scalar

if TYPE_CHECKING:
    from .topology.disk_pcot import DiskPCOT
    from .topology.measured_pcot import VelocityMeasuredPCOT
    from .topology.measured_series import MeasuredSeriesTracking
    from .topology.pcot_series import PCOTFrame


@dataclass(frozen=True, slots=True, eq=False)
class VectorFieldSeries:
    """Velocity samples with shape (nt, ny, nx, 2) at increasing physical times.

    Time interpolation is linear, with bilinear spatial interpolation on each
    frame. The domain and boundary semantics are shared by all snapshots.
    """

    grid: Grid2D
    times: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        times = _axis(self.times, "times", minimum=1)
        values = _real_array(self.values, "values", copy=True)
        if values.shape != (len(times), *self.grid.shape, 2):
            raise ValueError("Expected values with shape (nt, ny, nx, 2).")
        self.grid._validate_vectors(values)
        values.setflags(write=False)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "values", values)

    def _interval(self, time: float) -> tuple[int, float]:
        time = _real_scalar(time, "time")
        if not np.isfinite(time) or not self.times[0] <= time <= self.times[-1]:
            raise ValueError("time must be a finite scalar in the sampled time range.")
        index = int(np.searchsorted(self.times, time, side="right")) - 1
        if self.times[index] == time:
            return index, 0.0
        fraction = (time - self.times[index]) / (self.times[index + 1] - self.times[index])
        return index, fraction

    def at(self, time: float) -> VectorField2D:
        """Return a stationary snapshot, interpolating between frames as needed."""
        i, fraction = self._interval(time)
        values = self.values[i]
        if fraction:
            values = (1 - fraction) * values + fraction * self.values[i + 1]
        return VectorField2D.from_array(values, grid=self.grid)

    def evaluate(self, time: float, points: npt.ArrayLike) -> np.ndarray:
        """Evaluate velocities directly at one time and any batch of spatial points."""
        i, fraction = self._interval(time)
        locations = self.grid._locations(points)
        first = _bilinear(self.values[i], *locations)
        if not fraction:
            return first
        second = _bilinear(self.values[i + 1], *locations)
        return (1 - fraction) * first + fraction * second

    def pcot_frames(
        self, extractor: Callable[[float, VectorField2D], DiskPCOT], *,
        series_id: str, convention: str,
    ) -> Iterator[PCOTFrame]:
        """Apply a witnessed disk extractor to each measured snapshot in order.

        The callback supplies a DiskPCOT, or raises ValueError to diagnose an
        unsupported observation. Other exceptions propagate.
        """
        from .topology.disk_pcot import DiskPCOT
        from .topology.pcot_series import PCOTFrame

        for time, values in zip(self.times, self.values):
            t = float(time)
            snapshot = VectorField2D.from_array(values, grid=self.grid)
            try:
                disk = extractor(t, snapshot)
            except ValueError as exc:
                yield PCOTFrame(t, series_id, convention, failure=str(exc) or "extractor ValueError")
                continue
            if not isinstance(disk, DiskPCOT):
                raise TypeError("pcot_frames extractor must return a witnessed DiskPCOT")
            yield PCOTFrame(t, series_id, convention, disk)

    def cot_frames(
        self, *, series_id: str, domain: str = "auto", **trace_options,
    ) -> Iterator[PCOTFrame]:
        """Decode rooted ordinary words of sampled stationary frames, retaining failures."""
        from .analysis import VelocityTopology
        from .topology.pcot_series import PCOTFrame

        if domain not in ("auto", "open_disk"):
            raise ValueError("domain must be 'auto' or 'open_disk'")
        options = tuple(sorted(trace_options.items()))
        convention = f"VelocityTopology.planar_cot(domain={domain!r}, trace={options!r})"
        for time, values in zip(self.times, self.values):
            t = float(time)
            snapshot = VectorField2D.from_array(values, grid=self.grid)
            try:
                word = VelocityTopology(snapshot).planar_cot(domain=domain, **trace_options)
            except ValueError as exc:
                yield PCOTFrame(t, series_id, convention, failure=str(exc))
                continue
            yield PCOTFrame(t, series_id, convention, word)

    def measured_pcot_frames(
        self,
        *,
        method: str = "auto",
        adjacency: str = "pl-main",
        weights: str = "area",
        orientation: int = 1,
    ) -> tuple[VelocityMeasuredPCOT, ...]:
        """Extract a Measured PCOT (with stream-function provenance) for every frame."""
        from .topology.measured_pcot import measured_pcot_from_velocity

        return tuple(
            measured_pcot_from_velocity(
                VectorField2D.from_array(frame_values, grid=self.grid),
                method=method,
                adjacency=adjacency,
                weights=weights,
                orientation=orientation,
            )
            for frame_values in self.values
        )

    def track_measured_pcot(
        self,
        *,
        method: str = "auto",
        adjacency: str = "pl-main",
        weights: str = "area",
        orientation: int = 1,
        **track_options,
    ) -> MeasuredSeriesTracking:
        """Extract Measured PCOT frames and track vortex bands across time via FGW coupling."""
        from .topology.measured_series import track_measured_series

        frames = self.measured_pcot_frames(
            method=method, adjacency=adjacency, weights=weights, orientation=orientation
        )
        return track_measured_series(
            self.times.tolist(), [f.reeb for f in frames], **track_options
        )
