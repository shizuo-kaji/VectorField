"""Discrete scalar topology, planar saddle connections, and Hamiltonian COTs.

Scalar graph methods take observations and an explicit adjacency. Velocity
methods use the bilinear model on a rectilinear grid. DiskPCOT and
RibbonOrbitTree describe known orbit structures with exact heights.
"""

from .band_connectivity import OpenInterval, RawBandConnectivity
from .cot_interchange import (
    disk_from_cot,
    disk_interior_cot,
    read_psiclone_word,
    write_psiclone_word,
)
from .disk_distance import marked_distance, reference_distances
from .disk_pcot import DiskPCOT
from .disk_simplify import DiskSimplification, simplify_disk
from .domain import RectilinearMesh
from .interval_diagram import IntervalDiagram, interval_diagram
from .measured_pcot import (
    MeasuredReebGraph,
    MeasureNetwork,
    ReebArc,
    ReebNode,
    VelocityMeasuredPCOT,
    VortexFeature,
    WeightedDomain,
    barrier_image,
    build_measured_reeb_graph,
    coarsen_measured_reeb,
    coorbit_cdf,
    coorbit_w1_distance,
    disk_pcot_to_measured_reeb,
    domain_from_grid,
    extract_reeb_vortex_features,
    measured_pcot_from_velocity,
    measured_reeb_to_disk_pcot,
    mpcot_fgw_coupling,
    mpcot_fgw_distance,
    mpcot_tlb_distance,
    path_1d_domain,
    raw_graph_to_measure_network,
    reeb_to_measure_network,
    signed_height_barrier_descriptor,
)
from .measured_series import (
    ArcSummary,
    MeasuredSeriesTracking,
    MPCOTBarycenterResult,
    TrackingEvent,
    TrackingStep,
    VortexTrack,
    mpcot_barycenter,
    mpcot_geodesic,
    track_measured_series,
)
from .orbit_tree import OrbitTree
from .pcot_series import PCOTFrame, PCOTSummary, summarize_pcot_series
from .persistence import H0Result, lower_star_h0
from .planar_cot import PlanarNode, parse_planar_word
from .planar_diagram import decode_planar_diagram
from .reeb_order import FiniteReebPoset, discrete_reeb_poset
from .ribbon_orbit import RibbonOrbitTree
from .separatrix import Extraction, extract_saddle_connections
from .separatrix_diagram import planar_diagram_from_connections
from .velocity_grid import Equilibrium, VelocityGrid

__all__ = [
    "ArcSummary",
    "DiskPCOT",
    "DiskSimplification",
    "Equilibrium",
    "Extraction",
    "FiniteReebPoset",
    "H0Result",
    "IntervalDiagram",
    "MPCOTBarycenterResult",
    "MeasureNetwork",
    "MeasuredReebGraph",
    "MeasuredSeriesTracking",
    "OpenInterval",
    "OrbitTree",
    "PCOTFrame",
    "PCOTSummary",
    "PlanarNode",
    "RawBandConnectivity",
    "RectilinearMesh",
    "ReebArc",
    "ReebNode",
    "RibbonOrbitTree",
    "TrackingEvent",
    "TrackingStep",
    "VelocityGrid",
    "VelocityMeasuredPCOT",
    "VortexFeature",
    "VortexTrack",
    "WeightedDomain",
    "barrier_image",
    "build_measured_reeb_graph",
    "coarsen_measured_reeb",
    "coorbit_cdf",
    "coorbit_w1_distance",
    "decode_planar_diagram",
    "discrete_reeb_poset",
    "disk_from_cot",
    "disk_interior_cot",
    "disk_pcot_to_measured_reeb",
    "domain_from_grid",
    "extract_reeb_vortex_features",
    "extract_saddle_connections",
    "interval_diagram",
    "lower_star_h0",
    "marked_distance",
    "measured_pcot_from_velocity",
    "measured_reeb_to_disk_pcot",
    "mpcot_barycenter",
    "mpcot_fgw_coupling",
    "mpcot_fgw_distance",
    "mpcot_geodesic",
    "mpcot_tlb_distance",
    "parse_planar_word",
    "path_1d_domain",
    "planar_diagram_from_connections",
    "raw_graph_to_measure_network",
    "read_psiclone_word",
    "reeb_to_measure_network",
    "reference_distances",
    "signed_height_barrier_descriptor",
    "simplify_disk",
    "summarize_pcot_series",
    "track_measured_series",
    "write_psiclone_word",
]
