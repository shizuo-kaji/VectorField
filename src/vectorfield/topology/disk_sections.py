"""Open-interval components for the continuous monotone bands of a disk carrier.

Band IDs refer to edges of this particular carrier. Each intersected open band
contributes a connected segment. Such segments meet precisely at orbit vertices
whose heights lie strictly inside the interval. This uses the given continuous
orbit bands, without interpolating a sampled vertex-valued graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .band_connectivity import OpenInterval

if TYPE_CHECKING:
    from .disk_pcot import DiskPCOT


@dataclass(frozen=True)
class DiskSection:
    """Band IDs in each component, with the physical boundary marked when present."""

    interval: OpenInterval
    components: tuple[tuple[int, ...], ...]
    boundary_component: int | None


def disk_section(tree: DiskPCOT, interval: OpenInterval) -> DiskSection:
    """Compute connected components of the open interval's inverse image."""
    if not isinstance(interval, OpenInterval):
        raise TypeError("interval must be an OpenInterval")
    component_of = [-1] * len(tree.edges)
    components: list[list[int]] = []
    for start, (low, high) in enumerate(tree.edges):
        if component_of[start] >= 0:
            continue
        if tree.heights[high] <= interval.lower or tree.heights[low] >= interval.upper:
            continue
        index = len(components)
        components.append([])
        component_of[start] = index
        pending = [start]
        while pending:
            band = pending.pop()
            for vertex in tree.edges[band]:
                if interval.lower < tree.heights[vertex] < interval.upper:
                    # All incident bands meet the interval at an included
                    # vertex, even if their other endpoint is outside.
                    for _, neighbor in tree.neighbors[vertex]:
                        if component_of[neighbor] == -1:
                            component_of[neighbor] = index
                            pending.append(neighbor)

    # Scanning in input-band order orders both levels without sorting.
    for band, index in enumerate(component_of):
        if index >= 0:
            components[index].append(band)
    mark = None
    if interval.lower < tree.heights[tree.boundary] < interval.upper:
        _, boundary_band = tree.neighbors[tree.boundary][0]
        mark = component_of[boundary_band]
    return DiskSection(interval, tuple(tuple(group) for group in components), mark)


def inclusion_map(tree: DiskPCOT, small: OpenInterval, large: OpenInterval) -> tuple[int, ...]:
    """Return target component indices, one for each source component in order."""
    if not isinstance(small, OpenInterval) or not isinstance(large, OpenInterval):
        raise TypeError("small and large must be OpenIntervals")
    if not small.is_subset_of(large):
        raise ValueError("the source interval must be contained in the target interval")
    source = disk_section(tree, small)
    target = disk_section(tree, large)
    target_of = {band: index for index, component in enumerate(target.components)
                 for band in component}
    # Inclusion carries every intersected band segment into its larger
    # segment. All bands in a source component therefore have the same image.
    return tuple(target_of[component[0]] for component in source.components)
