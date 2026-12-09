"""Planar vector field interpolation, topology, numerical analysis and visualization."""

from importlib import import_module

__version__ = "0.3.0"

# Keep exact topology, plotting and numerical solvers independent at import time.
_exports = {
    "analysis": ("ScalarTopology", "VelocityTopology"),
    "core": (
        "Grid2D",
        "VectorField2D",
        "divergence_curl",
        "gradient_field",
        "hamiltonian_field",
        "integrate_field",
        "integrate_interpolated",
    ),
    "decomposition": (
        "HelmholtzHodgeDecomposition", "fft_helmholtz_hodge_decomposition",
        "natural_helmholtz_hodge_decomposition",
    ),
    "flow_graph": ("ProjectedFlowGraph", "projected_flow_graph"),
    "interpolation": ("RBFVectorFieldInterpolator",),
    "io": ("read_field_csv", "write_field_csv", "read_raw_components", "write_raw_components"),
    "lic": ("line_integral_convolution", "plot_lic"),
    "koopman": ("build_koopman_generator", "build_koopman_generator_scharr"),
    "plotting": (
        "plot_scalar_field",
        "plot_vector_field",
        "plot_separatrices",
        "plot_persistence_diagram",
    ),
    "temporal": ("VectorFieldSeries",),
    "semidiscrete": ("SemidiscreteTransport", "semidiscrete_transport"),
    "transport": ("PointCloudTransport", "optimal_assignment_transport"),
}
_modules = {name: module for module, names in _exports.items() for name in names}
__all__ = [name for names in _exports.values() for name in names]


def __getattr__(name):
    if name not in _modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_modules[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
