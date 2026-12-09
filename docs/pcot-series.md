# Disk PCOT time series, COT interchange, and branch simplification

`summarize_pcot_series` compares `DiskPCOT` observations across time using heights, branch connections, the physical boundary, and the direction of time. A velocity snapshot can directly yield a planar COT word when the planar model applies. Constructing a disk PCOT also requires the energy of each center and saddle, a regular physical boundary with a known height, and evidence for the Hamiltonian orientation. [Velocity-derived COT and disk assumptions](topology.md)

## Compare a known flow over time

Consider the Hamiltonian

```math
H_a(x,y) = a \left( \frac{x^4}{4} - \frac{x^3}{3} - x^2 + \frac{y^2}{2} \right).
```

For positive $`a`$, the level $`H_a=a`$ is a regular boundary enclosing both wells. Its interior contains two centers and one saddle. With the velocity convention $`(u,v)=(\partial_y H_a,-\partial_x H_a)`$, the horizontal velocity at $`(0,1)`$ gives the coefficient $`a`$. The analytic formula supplies the heights at each observation.

![Two orbit trees on the same energy scale. Doubling the coefficient doubles the well depths and boundary height. The observation sequence has two PCOT states, one COT state, and a gap at time 2.](pcot-series.png)

Read the trees from either center up to the common saddle. Both trees have the same branch connections and orientation. Doubling $`a`$ changes the boundary height from 1 to 2 and the shallow well's depth from $`5/12`$ to $`5/6`$. In the timeline, numbers are state IDs within each row. Crosses mark the zero field, where a Morse disk cannot be extracted. [Reproduce the figure](../examples/generate_pcot_series_figure.py)

```python
from fractions import Fraction as F

import numpy as np
from vectorfield import Grid2D, VectorFieldSeries
from vectorfield.topology.cot_interchange import disk_from_cot, read_psiclone_word
from vectorfield.topology.disk_simplify import simplify_disk
from vectorfield.topology.pcot_series import summarize_pcot_series

grid = Grid2D(np.arange(-4, 5), np.arange(-4, 5))
x, y = np.meshgrid(grid.x, grid.y)
velocity = np.stack((y, -x * (x + 1) * (x - 2)), axis=-1)
series = VectorFieldSeries(grid, [0, 0.5, 2, 3], [a * velocity for a in (1, 1, 0, 2)])
interior = read_psiclone_word("b--{s-,s-}")

def witnessed_disk(time, snapshot):
    a = F(float(snapshot.u[5, 4]))
    if a <= 0:
        raise ValueError("A Morse disk in this example requires a positive coefficient.")
    heights = {(): 0, (0,): -8 * a / 3, (1,): -5 * a / 12}
    return disk_from_cot(interior, heights=heights, boundary_height=a, orientation=1)

frames = list(series.pcot_frames(witnessed_disk, series_id="wells", convention="analytic H, cap=a"))
summary = summarize_pcot_series(frames)
assert [(r.first_time, r.last_time, r.samples) for r in summary.runs] == [(0, 0.5, 2), (3, 3, 1)]
assert len(summary.states) == 2
assert summary.observations[2].failure and not summary.transitions
assert len(summarize_pcot_series(frames, state="cot").states) == 1

reduced = simplify_disk(frames[0].value, F(1, 2))
assert [branch.persistence for branch in reduced.removed] == [F(5, 12)]
assert not simplify_disk(frames[-1].value, F(1, 2)).removed
```

The first run spans the observed interval `[0, 0.5]` and contains two samples. The failed observation at time 2 separates the runs, so the summary counts no transition across that gap. The simplification threshold of one half removes the shallow branch at time 0 and retains it at time 3.

## Frames and summaries

- Wrap an existing disk or word in `PCOTFrame(time, series_id, convention, value)`. For a missing observation or a failed model assumption, use `PCOTFrame(time, series_id, convention, failure="reason")`. The extractor passed to `pcot_frames` takes an observation time and the field at that time and returns a disk. If the input falls outside the model, raise a `ValueError` stating the reason.
- For the COT words of steady velocity snapshots, use `summarize_pcot_series(series.cot_frames(series_id="flow"), state="cot")`. At each time, `VelocityTopology.planar_cot` checks the domain, divergence, separatrices, and other assumptions. The default is `domain="auto"`. Set `domain="open_disk"` only when you have independently established a regular outer band. Passing the resulting word to PCOT mode records the missing height information as the frame’s failure reason.
- Use a different `convention` for a different construction method, root choice, calibration, energy origin, or unit. A change in convention ends the run and excludes the transition across the change. Observations from multiple series may be interleaved. Times within each series must increase strictly.
- `states` contains representatives in order of first observation. `observations` gives a state ID or failure reason for each frame, `runs` lists the observed intervals, and `transitions[(i, j)]` counts changes between consecutive distinct states. Repeated observations of the same state contribute to its run’s sample count. `min_samples=k` counts a transition only when the runs on both sides contain at least `k` consecutive samples. The summary keeps all runs and never joins transitions across a short run.
- Vertex numbering, band numbering, and regular edge subdivisions leave the PCOT state unchanged. The algorithm traverses each frame’s tree once to assign subtree IDs and compares the frame with the previous observation in its series. With `distances=True`, `distance_from_previous` records the exact boundary-marked distance between consecutive disks under the same convention. A pair with different orientations receives a `distance_failure`. Computing distances between distinct trees uses an exact search intended for small trees.

The summary describes changes between observations. Locating a bifurcation in time or determining particle motion in an unsteady flow requires additional temporal information.

## PsiClone text and ordinary COT

`read_psiclone_word` and `write_psiclone_word` exchange the following forms of full PsiClone notation using plain text. They require no external package or serialized object.

| Interchange notation | Planar COT terms and ports |
| --- | --- |
| `a0(...)`, `a±(...)`, `a2(...,...)` | The ordered A sequence of `a_empty`, a signed interior, and positive and negative C sequences, respectively. An empty list may be blank or written as `L`. |
| `s±`, `b±±{...,...}`, `b±∓(...,...)` | A center, two interchangeable branches with the same sign, and two opposite-sign branches ordered by sign, respectively. |
| `B±{...}`, `c±(...,...)` | `beta±` has a cyclic C sequence, with rotations identified. `c±` has a signed B term and a linear C sequence of the opposite sign whose order is preserved. A period (`.`) separates sequence entries. The reader also checks that `L+` and `L-` in a C sequence match the port sign. |

The input is a complete `a0` root or a signed B subtree. By default, spell out every port. A label such as `b--` by itself could also represent a display truncated at a depth limit. **If the source is known to use standard PsiClone abbreviations**, call `read_psiclone_word(text, abbreviated=True)`. The grammar then fills in the omitted centers and empty lists of a bare nonterminal label. This mode reads the legacy examples `a0(a+.a+.a2(c+,L).a-.a-)` and `b+-(B+{c+.c+.c+(b++,c-)},s-)`. Under the same assumption, you can construct the double-well disk above from `read_psiclone_word("b--", abbreviated=True)` and the same measured heights. Depth-truncated diagrams, TeX, and custom annotations fall outside the interchange grammar. Interchange normalizes the starting position of cyclic sequences and differences in delimiters.

`disk_interior_cot(disk)` extracts the ordinary COT subtree inside the disk boundary. Use `write_psiclone_word(disk_interior_cot(disk))` to export it. `disk_from_cot` also accepts the disk root returned by `VelocityTopology.planar_cot` and a complete word cut at the band containing the physical boundary. The dictionary of critical heights uses paths of child indices in the **normalized interior subtree** as keys. When siblings have identical words, record which observed point corresponds to each sibling. This reconstruction applies to disks with one saddle per branching fiber. An interior boundary representing a hole or a compound saddle causes a validation error. For a round trip that also preserves regular subdivisions and original band numbers, use `DiskPCOT.to_dict()` and `DiskPCOT.from_dict()`.

## Simplify branches by energy

`simplify_disk(tree, max_persistence)` applies the sublevel $`H_0`$ elder rule when every branch ascends toward the physical boundary. When branches descend toward the boundary, it applies the same rule to $`-H`$. It removes each finite branch whose difference between birth and merge heights is at most the threshold, following the branch to its attachment. Each surviving finite branch attaches to a longer branch. Together the survivors form a subtree that preserves the boundary, the essential branch, and the original heights. Supply the threshold as an `int` or `Fraction` in the same units as the energy.

`source_vertices` and `source_bands` map IDs in the result to their original IDs. For each removed branch, `removed` records the vertices from the original center through the merge point, together with the branch lifetime. A merge point shared with a retained branch appears in both records. The method requires a merge tree with an unambiguous elder choice. Disks containing both splits and merges and trees with tied center birth heights fall outside its scope. Simplification provides neither a distance error bound for general disks nor a construction of a perturbation of the physical field.
