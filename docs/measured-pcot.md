# Measured PCOT and stability

A narrow connection between two vortices can change the topology of a level set. Measured Persistent COT (MPCOT) asks **how much height a path must traverse to join two points**, and **how much area sees each such barrier**. This gives a way to compare flows even when a perturbation changes the number of branches. The theorem below concerns scalar heights on a fixed weighted graph. For velocity observations, first choose a stream-function reconstruction and inspect its residual. [Field topology](topology.md) · [Worked notebook](../notebook/04_measured_pcot.ipynb)

## From level sets to a measured graph

For a scalar field $`f`$ on a domain $`M`$, collapse each **connected component of a level set** to one point. Write $`R_f`$ for the resulting Reeb graph and $`q_f`$ for the quotient map. Each point of the graph inherits a height $`h`$. If $`\mu`$ is the area measure, the mass of a set of graph points is the area of its entire preimage.

```math
h(q_f(x))=f(x), \qquad
\nu(A)=\bigl((q_f)_*\mu\bigr)(A)=\mu\bigl(q_f^{-1}(A)\bigr).
```

An arc represents a family of level-set components between critical levels. For a single family of regular closed Hamiltonian streamlines with physical area measure, the density of area per unit height is the orbital period. Indeed, the coarea formula gives the integral of $`1/\lVert\nabla f\rVert`$ along one orbit, and $`\lVert\nabla f\rVert`$ is the flow speed. Normalizing the total area to one divides this density by the domain area.

![Two wells of equal depth in a scalar field, their separate contours at height −0.5, and a Reeb graph with a heavier branch for the wider well.](measured-pcot-area.png)

Both wells extend from −1 to 0. On the 101 × 61 PL grid, their branches, including their minima, carry about 15.0% and 5.6% of the sampled area. The connected exterior plateau carries the other 79.4% at one graph point. Line thickness in this diagram encodes total branch mass. In the Flow-Area Barcode, width varies with the local density along each band.

- **PL field.** `ScalarTopology.measured_pcot` uses an explicit triangulation such as `pl-main` or `pl-anti`. With `weights="area"` the implementation assigns dual-cell areas to the sampled vertices and normalizes their sum to one. The graph records the original total in `total_area`. `weights="uniform"` instead assigns the same mass to every sample.
- **Raw samples.** `raw_graph_to_measure_network` uses paths along the supplied edges and the original vertex heights, including ties. Choosing axial edges, adding diagonal edges, or interpolating across triangles can change which paths are available.
- **Finite network.** `MeasuredReebGraph.to_measure_network(arc_bins=...)` distributes the interior mass of a monotone arc between neighboring height knots for positive `arc_bins`. With `arc_bins=0` it concentrates that mass at its mean height. Both choices preserve total mass and mean height. Sampling arcs and pruning leaves are separate approximations when comparing two extracted graphs.

## Distances and the stability inequality

Consider a finite connected graph with a probability mass on its vertices. The **band span** $`w_f(x,y)`$ is the width of the narrowest height interval containing all the heights on some path from $`x`$ to $`y`$. A path between two equal-height wells can still have positive span when it must cross a higher saddle. This path construction also applies to a Reeb graph. [Bauer, Ge and Wang, *Measuring Distance between Reeb Graphs*](https://arxiv.org/abs/1307.2839)

```math
w_f(x,y)=\min_{\gamma\,:\,x\leadsto y}
\left(\max_{v\in\gamma} f(v)-\min_{v\in\gamma} f(v)\right).
```

Three comparisons retain successively more information. In the formulas below, $`\pi`$ ranges over couplings of the two vertex measures. Under a coupling, $`(X,Y)`$ is a matched pair and $`(X',Y')`$ is an independent second pair. The exponent $`p`$ is 1 or 2.

| Comparison | What it matches |
| --- | --- |
| Co-Orbit $`W_1`$ | The distributions of spans between two independent random points in each graph. |
| Third lower bound, $`\mathrm{TLB}_p`$ | For each point, the distribution of spans to an independently sampled point. A linear transport problem matches these distributions by mass. |
| Gromov–Wasserstein, $`d_{\mathrm{GW},p}`$ | A single coupling of the points. The cost compares all pairwise spans induced by this same coupling. |

Let $`P_f`$ be the law of $`w_f(X,X')`$ and $`P_f^x`$ the law of $`w_f(x,X')`$. VectorField uses the following normalization.

```math
\mathrm{TLB}_p(f,g)
 =\tfrac12\inf_\pi\left(\mathbb E_\pi
      W_p(P_f^X,P_g^Y)^p\right)^{1/p}.
```

```math
d_{\mathrm{GW},p}(f,g)
 =\tfrac12\inf_\pi\left(\mathbb E_{\pi\otimes\pi}
      \lvert w_f(X,X')-w_g(Y,Y')\rvert^p\right)^{1/p}.
```

**Stability under height perturbations.** Take two fields on the **same graph, with the same edges and vertex masses**. Use the uncapped structural distance (`alpha=0`, `cap_scale=None`). Write $`\delta`$ for the smallest maximum change in height after allowing an additive offset. Flat regions and tied critical values are allowed.

```math
\delta=\inf_{c\in\mathbb R}\lVert f-g-c\rVert_\infty
      =\tfrac12\bigl(\max(f-g)-\min(f-g)\bigr).
```

```math
\tfrac12 W_1(P_f,P_g)
\;\le\;\mathrm{TLB}_1
\;\le\;\mathrm{TLB}_2
\;\le\;d_{\mathrm{GW},2}
\;\le\;\delta .
```

**Why the upper bound holds.** After aligning the heights by the optimal offset, both extrema along any fixed path move by at most $`\delta`$. Its span changes by at most $`2\delta`$. Minimizing over the same paths preserves this bound. Matching each vertex to itself now costs at most $`\delta`$, including the factor of one half. This argument works for either supported exponent. Independently changing adjacency, vertex masses, or arc sampling requires a separate comparison.

**Why the lower bounds hold.** For any point coupling, the second matched pair induces a feasible coupling of the two row distributions at each first matched pair. The optimal row cost can only be smaller. Mixing optimal row couplings gives a feasible coupling of the global span laws. Finally, on probability measures the first moment is bounded by the root mean square, both within each row and over matched rows. These arguments give the displayed inequalities using the GW lower-bound construction. [Mémoli, *Gromov–Wasserstein Distances and the Metric Approach to Object Matching*](https://doi.org/10.1007/s10208-011-9093-5)

![A four-vertex graph with one perturbed tip and the resulting distances as the height change increases.](measured-pcot-stability.png)

At zero perturbation the tip and its neighbor share a height. Raising just the tip by 0.2 gives a shift-adjusted input bound of 0.1. The example below has uniform masses and computes a structural GW interval whose endpoints both equal 0.05. [Reproduce both figures](../examples/generate_measured_guide_figures.py).

```python
import numpy as np
from vectorfield.topology import (
    WeightedDomain, coorbit_w1_distance, mpcot_fgw_distance,
    raw_graph_to_measure_network,
)

graph = WeightedDomain(
    n_vertices=4, edges=((0, 1), (1, 2), (1, 3)), triangles=(),
    masses=np.full(4, 0.25), total_area=1.0, boundary=frozenset(),
    adjacency_kind="explicit",
)
a = raw_graph_to_measure_network(graph, [0, 1, 2, 1])
b = raw_graph_to_measure_network(graph, [0, 1, 2, 1.2])
lo, hi = mpcot_fgw_distance(a, b, alpha=0, p=2, return_bounds=True)
np.testing.assert_allclose([coorbit_w1_distance(a, b) / 2, lo, hi],
                           [0.025, 0.05, 0.05], atol=1e-10)
```

## Interpreting the solver output

`mpcot_tlb_distance` integrates the weighted row quantile functions between their jumps by default. A positive integer `n_quantiles` selects midpoint quadrature, whose error can have either sign. `mpcot_fgw_distance(..., return_bounds=True)` returns the exact-integral TLB and the cost of a feasible coupling, subject to solver and floating-point tolerances. A gap between the endpoints measures the remaining uncertainty about the global optimum. The input stability bound applies to the optimum. A numerical coupling can have higher cost than the identity coupling.

With `alpha>0`, fused GW also compares mean-centered heights and, when requested and available, distances to the marked boundary. The default is `alpha=0.25`. Centering makes additive height shifts invisible. Structure alone also gives identical spans for $`f`$ and $`-f`$, so it cannot distinguish opposite signs of a Hamiltonian. Signed features can distinguish such flows when their mass distributions and symmetries permit. [Vayer et al., *Fused Gromov–Wasserstein Distance for Structured Objects*](https://doi.org/10.3390/a13090212)

**Stability of the fused optimum.** On the same raw graph, with common masses, the same marked boundary and the same feature settings, $`d_{\mathrm{FGW},p}\le\delta`$ also holds. Under the identity pairing, subtracting the mean of the aligned height difference leaves a centered difference of at most $`2\delta`$. Taking the minimum span to the common boundary also changes that feature by at most $`2\delta`$. The implementation uses the root mean square of the feature differences and a convex combination of the structural and feature costs raised to power $`p`$. This bounds the identity-coupling cost by $`\delta`$ after the $`p`$th root and the factor of one half. The same argument applies with a common `cap_scale` because its transform is 1-Lipschitz.

A network with $`K`$ support points stores a dense $`K\times K`$ span matrix. Comparing two networks with $`K`$ and $`L`$ points introduces $`KL`$ transport variables. Co-Orbit $`W_1`$ uses a one-dimensional comparison of span distributions. TLB adds a linear transport solve, and the FGW upper bound uses repeated transport solves during a multistart search. Leaf pruning and `arc_bins` control the size of the finite comparison.

## When a spike has small influence

Set `alpha=0`, `p=1` and `cap_scale` to a positive $`\tau`$. The transform $`k_\tau(t)=\tau\tanh(t/\tau)`$ bounds every structural entry between zero and $`\tau`$. Suppose every pair whose span changes has at least one endpoint in a set of mass $`\eta`$. Two independent samples hit this set at least once with probability $`2\eta-\eta^2`$. The identity coupling then gives

```math
d_{\mathrm{GW},1}^{\,\mathrm{capped}}
\le \tfrac12(2\eta-\eta^2)\tau
\le \eta\tau .
```

A three-vertex path shows why the endpoint condition matters. Start with height zero everywhere. Give the middle vertex mass $`\eta`$ and each leaf mass $`(1-\eta)/2`$. Raising the middle to a positive height $`H`$ changes the span **between the two leaves** to $`H`$. Since the original spans all vanish, every coupling pays at least $`(1-\eta)^2 k_\tau(H)/4`$ for pairs drawn from opposite leaves. That contribution stays positive as $`\eta`$ tends to zero at fixed $`H`$. Mean-centered height features can likewise change at vertices outside the spike.

## What pruning costs

For a monotone leaf band $`U`$ attached at $`s`$, collapse its mass onto $`s`$. Define its **excess volume** $`V(U)`$ and **effective area** for a nonzero height range $`\Delta h`$ by

```math
V(U)=\int_U\lvert h(x)-h(s)\rvert\,d\nu(x),
\qquad
A_{\mathrm{eff}}(U)=V(U)/\Delta h .
```

The contraction preserves total mass. Spans between retained points stay the same because a leaf cannot provide a shortcut. A point on the leaf moves through span $`\lvert h(x)-h(s)\rvert`$. By the triangle inequality, the change in any pairwise span is bounded by the sum of its two endpoint displacements. Integrating under the contraction coupling and applying the factor of one half gives $`d_{\mathrm{GW},1}\le V(U)`$. Summing over successive contractions bounds their total structural error. The uncapped certificate assumes `cap_scale=None` throughout. With a fixed cap, the implementation accumulates the integral of $`k_\tau(\lvert h(x)-h(s)\rvert)`$ for the corresponding capped structural cost.

Use `coarse, records = rg.coarsen(max_total_error=budget, min_excess_volume=threshold)` to limit cumulative cost while removing small leaves. Read the bound from `coarse.coarsening_error_bound`. This bound concerns leaf contraction on the represented graph. Reconstructing a stream function from velocities and projecting arc masses onto a finite set of knots introduce their own errors. [Measured PCOT implementation](../src/vectorfield/topology/measured_pcot.py) · [Regression examples](../tests/topology/test_measured_pcot.py)
