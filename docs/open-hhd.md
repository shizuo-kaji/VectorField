# Natural Helmholtz–Hodge decomposition on an open rectangle

Use `natural_helmholtz_hodge_decomposition(field)` for velocities sampled on a uniform grid whose four sides bound an observation window. It returns a gradient component (`gradient`), a Hamiltonian component (`hamiltonian`), a harmonic residual (`harmonic`), and scalar potentials for the first two components, all on the input grid. For example, a uniform current passing through the rectangle lies entirely in the harmonic residual.

```python
import numpy as np
from vectorfield import Grid2D, VectorField2D, natural_helmholtz_hodge_decomposition

grid = Grid2D(np.linspace(-2, 2, 81), np.linspace(-1, 1, 61))
x, y = np.meshgrid(grid.x, grid.y)
field = VectorField2D(x + 1, y - 0.5, grid=grid)
parts = natural_helmholtz_hodge_decomposition(field)
reconstructed = parts.gradient.values + parts.hamiltonian.values + parts.harmonic.values
np.testing.assert_allclose(reconstructed, field.values, atol=1e-14)
```

## Boundary interpretation

Inside the rectangle $D$, compute the divergence $d=\partial_x u+\partial_y v$ and vorticity $c=\partial_x v-\partial_y u$ of the velocity $(u,v)$. Extend these two **sources** by zero outside the rectangle. The model permits flow through the sides of the observation window as well as circulation. In the continuous model, velocity induced inside the window by exterior sources belongs to the harmonic component. [Bhatia, Pascucci and Bremer, *The Natural Helmholtz-Hodge Decomposition for Open-Boundary Flow Analysis*](https://bhatiaharsh.github.io/docs/pubs/2014_TVCG_nHHD.pdf)

Convolution with the free-space Green's function $G(r)=\log(|r|/\ell)/(2\pi)$ gives $\phi=G*d$ and $H=-G*c$. These satisfy $\Delta\phi=d$ and $\Delta H=-c$. With the package's sign convention, the velocity is

$$
(u,v)=\nabla\phi + (H_y,-H_x) + h.
$$

The reference length $\ell$ is the length of the rectangle's longer side. The additive constant in each potential is chosen to give it zero mean over the grid points. This preserves the velocity response to total divergence and total circulation. Components restricted to the rectangle need not be mutually orthogonal, so their energies can sum to a value different from the energy of the input.

## Discretization and accuracy

The implementation treats the velocity inside each cell as bilinear. It integrates the outward normal flux and tangential circulation along the cell boundary and divides by the physical cell area to obtain cell-average divergence and vorticity. Each average is then held constant throughout its cell. Analytic formulas integrate $G,\partial_xG,\partial_yG$ over the entire cell, including singularities where an evaluation point coincides with a cell corner. The formulas require no arbitrary cutoff. The returned velocities are derivatives of the continuous potentials evaluated at grid points. Finite differences of the sampled potentials introduce a separate discretization error.

The convolution uses a zero-padded FFT of the free-space kernel and retains the part of the result free of contributions from periodic copies. For $N=n_x n_y$ grid points, this takes $O(N\log N)$ time and $O(N)$ memory. Computing the residual pointwise as $h=(u,v)-\nabla\phi-(H_y,-H_x)$ recovers the input to within roundoff when all three components are added. Cell averaging and finite resolution leave errors in the divergence and vorticity of the discrete residual.

The input must be a nonperiodic rectangle with `boundary="cropped"` and uniform spacing along each axis. The x and y spacings may differ. For a doubly periodic grid, use `fft_helmholtz_hodge_decomposition`.
