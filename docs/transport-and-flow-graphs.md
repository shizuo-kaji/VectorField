# Displacement fields and directed flow graphs

## Transport from a continuous density to points

`semidiscrete_transport` transports a continuous distribution on a rectangle to target points while minimizing the mean squared distance. For example, consider a uniform density on a rectangle of width 2 and height 1. If two points on its left and right edges receive masses in the ratio 1 to 3, the boundary between their regions lies 0.5 units from the left edge.

![Two shaded Laguerre cells in a rectangle. The left target receives the first quarter of the area and the right target receives the remaining three quarters.](transport-cells.png)

Each dot is a target site. The crosses mark the centroids at x = 0.25 and x = 1.25. Each arrow shows the displacement from the centroid to its assigned site. The target masses determine the cell areas because the source density is uniform. [Reproduce the figure](../examples/generate_flow_guide_figures.py)

```python
import numpy as np
from vectorfield import Grid2D, semidiscrete_transport

grid = Grid2D([0, 1, 2], [0, 1])
plan = semidiscrete_transport(grid, [[0, 0.5], [2, 0.5]], masses=[1, 3])
np.testing.assert_allclose(plan.centroids, [[0.25, 0.5], [1.25, 0.5]])
np.testing.assert_allclose(plan.displacements([[0.1, 0.5], [1.3, 0.5]]),
                           [[-0.1, 0], [0.7, 0]])
```

The grid axes specify the edges of the density cells. Supply a nonnegative, piecewise constant density as `density[j, i]` in an array of shape `(ny-1, nx-1)`. Multiplication by the physical cell area gives the mass used to normalize the distribution, including on nonuniform grids. Each target must have positive mass. Combine targets that coincide before calling the solver. The source and target distributions are each normalized to unit mass.

`cells[i]` contains the vertices of the Laguerre region assigned to `sites[i]`. Its probability mass and centroid are `masses[i]` and `centroids[i]`. `displacements(points)` returns the vector from each query point to its assigned target. Use `site_to_centroid` for the displacement from each target site to the centroid of its region. To convert displacements to velocities, divide by the time interval of the experiment.

The solver uses L-BFGS to update the weights of the dual problem. It clips the cells to the rectangle and integrates their masses and first moments. The weight gradient is the difference between computed and target probabilities. The result includes the maximum mass error, iteration count, and squared transport cost. The solver raises an exception if it fails to reach the requested absolute mass tolerance. This routine applies to nonperiodic rectangles. Use `optimal_assignment_transport` for a one-to-one assignment between point clouds. [Peyré and Cuturi, *Computational Optimal Transport*, Chapter 5](https://optimaltransport.github.io/pdf/ComputationalOT.pdf#page=96)

## Building a directed neighbor graph from velocity

At each grid point, `projected_flow_graph` projects the local velocity $v$ onto the displacement $d$ to each of its four or eight neighbors. It retains an edge when the projected rate $`(v\cdot d)/\lVert d\rVert^2`$ exceeds `min_rate` and the direction meets the `min_alignment` threshold. The calculation uses physical distances on a nonuniform grid and connects neighbors across the seam of a periodic axis. A cropped observation window contains only its sampled vertices.

```python
from vectorfield import VectorField2D, projected_flow_graph

grid = Grid2D([0, 1, 3], [0, 2], periods=(5, None))
field = VectorField2D(np.ones(grid.shape), np.zeros(grid.shape), grid=grid)
graph = projected_flow_graph(field, adjacency="axial")
assert sorted(graph.sizes) == [3, 3]   # Each row wraps once in x
assert graph.cyclic.all()
```

![Each of the two rows forms a directed three-vertex cycle. Edges of length 1 and 2 have projected rates 1 and 0.5 respectively.](periodic-grid.png)

Across the seam, the displacement from x = 3 to the next copy of x = 0 is +2. This gives the same rate of 0.5 as the edge from x = 1 to x = 3. The hollow symbols repeat existing vertices. Each colored row is one strongly connected component.

`rates` is a CSR matrix with vertex indices `j * nx + i`. The strongly connected component labels have the shape of the original grid. `sizes` gives the number of vertices per label. The `cyclic` mask marks grid points that belong to a directed cycle. The result depends on the selected neighborhood, grid resolution, and velocity threshold. Establishing a periodic orbit of the continuous flow or computing a Conley index requires separate verification.
