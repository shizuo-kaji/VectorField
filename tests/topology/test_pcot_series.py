from dataclasses import replace
from fractions import Fraction as F

import numpy as np
import pytest

from vectorfield import Grid2D, VectorFieldSeries
from vectorfield.topology.cot_interchange import (
    disk_from_cot,
    disk_interior_cot,
    read_psiclone_word,
    write_psiclone_word,
)
from vectorfield.topology.disk_distance import marked_distance
from vectorfield.topology.disk_pcot import DiskPCOT
from vectorfield.topology.disk_simplify import simplify_disk
from vectorfield.topology.examples.mixed_disk import mixed_disk_example
from vectorfield.topology.pcot_series import PCOTFrame, summarize_pcot_series
from vectorfield.topology.planar_cot import parse_planar_word

A = DiskPCOT((0, 3), ((0, 1),), 1)
B = DiskPCOT((1, 3), ((0, 1),), 1)
TREE = DiskPCOT((0, F(3, 2), 2, 3, 4, 6), ((0, 2), (1, 2), (2, 4), (3, 4), (4, 5)), 5)


def frame(t, value, series="run", method="disk"):
    return PCOTFrame(t, series, method, value, failure="unresolved" if value is None else None)


def test_exact_states_gaps_interleaved_series_conventions_and_sampled_bounds():
    # Different vertex IDs, band direction in storage and a regular subdivision.
    subdivided = DiskPCOT((3, 1, 0), ((1, 0), (2, 1)), 0)
    trace = iter([frame(0, A), frame(0, B, "other"), frame(F(1, 3), subdivided),
                  frame(2, None), frame(4, B), frame(5, B), frame(9, A),
                  frame(10, A, method="other-origin")])
    summary = summarize_pcot_series(trace, distances=True)
    assert summary.states == (A, B, A)
    assert [(r.first_time, r.last_time, r.samples) for r in summary.runs] == [
        (0, F(1, 3), 2), (0, 0, 1), (4, 5, 2), (9, 9, 1), (10, 10, 1)]
    assert summary.transitions == {(1, 0): 1}
    assert [o.distance_from_previous for o in summary.observations] == [
        None, None, 0, None, None, 0, 1, None]
    assert summary.observations[3].failure == "unresolved"
    flipped = replace(A, orientation=-1)
    summary = summarize_pcot_series([frame(0, A), frame(1, flipped)], distances=True)
    assert len(summary.states) == 2
    assert "orientation" in summary.observations[1].distance_failure


def test_minimum_samples_and_word_projection_never_bridge_dropped_frames():
    c = replace(A, heights=(2, 3))
    trace = [frame(i, v) for i, v in enumerate([A, A, B, c, c, A, A, None, B, B])]
    assert summarize_pcot_series(trace, min_samples=2).transitions == {(2, 0): 1}
    projection = summarize_pcot_series(trace, state="cot")
    assert len(projection.states) == 1
    assert [r.samples for r in projection.runs] == [7, 2]
    word = projection.states[0]
    gap = summarize_pcot_series([frame(0, A), frame(1, word), frame(2, B)])
    assert "lacks" in gap.observations[1].failure
    assert not gap.transitions
    assert summarize_pcot_series([frame(1, word)], state="cot").states == (word,)
    for bad in (0, False, 1.1):
        with pytest.raises(ValueError, match="min_samples"):
            summarize_pcot_series([], min_samples=bad)
    with pytest.raises(ValueError, match="increasing"):
        summarize_pcot_series([frame(4, None), frame(4, A)])
    with pytest.raises(ValueError, match="finite"):
        frame(float("nan"), A)
    with pytest.raises(ValueError, match="reason"):
        PCOTFrame(1, "run", "disk")


def test_all_interchange_port_types_and_signed_empty_cycles():
    text = "a0(a+(B+{c+(s+,L-).c+(b++{s+,s+},L-)}).a2(L+,c-(s-,L+)))"
    ordinary = read_psiclone_word(text)
    assert ordinary == parse_planar_word(
        "a_empty(a+(beta+{c+(sigma+,[]).c+(b++{sigma+,sigma+},[])}).a2([],[c-(sigma-,[])]))"
    )
    assert read_psiclone_word(write_psiclone_word(ordinary)) == ordinary
    assert read_psiclone_word("a0()") == parse_planar_word("a_empty()")
    for invalid in ("b--", "a0(a+)", "B+{c+(s+,L+)}", "a0(L-)", "s-!", "b-+(s+,s-)",
                    "a0(a+(s+)}", "s0", "b_empty(s-,B+{})", "B+{c+}"):
        with pytest.raises(ValueError):
            read_psiclone_word(invalid)
    with pytest.raises(ValueError, match="no symbol"):
        write_psiclone_word(parse_planar_word(A.decode_boundary_cut_word()))


def test_known_ordinary_short_words_expand_only_by_explicit_choice():
    short = "a0(a+.a+.a2(c+,L).a-.a-)"
    complete = "a0(a+(s+).a+(s+).a2(c+(s+,L-),L-).a-(s-).a-(s-))"
    nested = "b+-(B+{c+.c+.c+(b++,c-)},s-)"
    expanded = "b+-(B+{c+(s+,L-).c+(s+,L-).c+(b++{s+,s+},c-(s-,L+))},s-)"
    for word, full in ((short, complete), (nested, expanded)):
        with pytest.raises(ValueError, match="explicit ports"):
            read_psiclone_word(word)
        assert read_psiclone_word(word, abbreviated=True) == read_psiclone_word(full)
    assert read_psiclone_word("b+-(s+.s-)") == read_psiclone_word("b+-", abbreviated=True)
    assert read_psiclone_word("b--{s-.s-}") == read_psiclone_word("b--", abbreviated=True)
    assert read_psiclone_word("B+{c+(s+.L-)}") == read_psiclone_word("B+{c+}", abbreviated=True)
    inferred_centers = read_psiclone_word("b--", abbreviated=True)
    disk = disk_from_cot(inferred_centers, heights={(): 4, (0,): 0, (1,): 1},
                         boundary_height=5, orientation=1)
    assert disk_interior_cot(disk) == inferred_centers


@pytest.mark.parametrize("orientation", [1, -1])
def test_witnessed_lift_recovers_mixed_disk_and_rejects_missing_metadata(orientation):
    disk = DiskPCOT.from_ribbon(mixed_disk_example(orientation=orientation).orbit)
    word = disk_interior_cot(disk)
    assert read_psiclone_word(write_psiclone_word(word)) == word
    parent = disk.neighbors[disk.boundary][0][0]
    levels = {(): disk.heights[parent]}
    leaves = [v for v, _ in disk.neighbors[parent] if v != disk.boundary]
    for i, slot in enumerate(word.slots):
        sign = slot[0].kind == "B+"
        levels[(i,)] = next(disk.heights[v] for v in leaves if (
            disk.heights[v] > disk.heights[parent]) == (sign == (orientation == 1)))
    def lift(witness):
        return disk_from_cot(word, heights=witness, boundary_height=disk.heights[disk.boundary],
                             orientation=orientation)
    restored = lift(levels)
    assert disk_interior_cot(restored) == word
    assert marked_distance(restored, disk) == 0
    for rooted in (parse_planar_word(disk.decode_boundary_cut_word()),
                   parse_planar_word(f"b_empty{word.kind[-1]}({word.word()})")):
        assert disk_from_cot(rooted, heights=levels, boundary_height=disk.heights[disk.boundary],
                             orientation=orientation) == restored
    for wrong in ({}, {**levels, (2,): 7}, {**levels, (0,): levels[()]}):
        with pytest.raises(ValueError, match="witness"):
            lift(wrong)
    with pytest.raises(ValueError, match="unsupported"):
        disk_from_cot(read_psiclone_word("B+{}"), heights={(): 2}, boundary_height=3,
                      orientation=1)


@pytest.mark.parametrize("sign", [1, -1])
def test_simplification_uses_exact_h0_lifetimes_and_retains_source_incidence(sign):
    tree = TREE if sign == 1 else replace(TREE, heights=tuple(-h for h in TREE.heights),
                                          edges=tuple((b, a) for a, b in TREE.edges))
    assert simplify_disk(tree, 0).tree is tree
    first = simplify_disk(tree, F(1, 2))
    assert [(b.vertices, b.persistence) for b in first.removed] == [((1, 2), F(1, 2))]
    assert first.source_vertices == (0, 2, 3, 4, 5)
    assert first.source_bands == (0, 2, 3, 4)
    assert first.tree.heights == tuple(tree.heights[i] for i in first.source_vertices)
    assert [tuple(first.source_vertices[i] for i in e) for e in first.tree.edges] == [
        tree.edges[b] for b in first.source_bands]
    all_short = simplify_disk(tree, 1)
    assert len(all_short.removed) == 2
    assert disk_interior_cot(all_short.tree).symbol == ("sigma-" if sign == 1 else "sigma+")
    assert simplify_disk(first.tree, 1).tree == all_short.tree
    assert tree.heights[tree.boundary] == all_short.tree.heights[all_short.tree.boundary]
    with pytest.raises(ValueError, match="equal leaf births"):
        simplify_disk(DiskPCOT((0, 0, 1, 2), ((0, 2), (1, 2), (2, 3)), 3), 1)
    with pytest.raises(ValueError, match="merge tree"):
        simplify_disk(DiskPCOT.from_ribbon(mixed_disk_example().orbit), 1)


def test_real_series_ordinary_and_witnessed_paths_and_errors():
    grid = Grid2D([-1, 0, 1], [-1, 0, 1])
    x, y = np.meshgrid(grid.x, grid.y)
    rotation = np.stack((y, -x), axis=-1)
    series = VectorFieldSeries(grid, [0, .5, 2], [rotation, rotation * 0, -rotation])
    words = list(series.cot_frames(series_id="run"))
    assert words[0].value.word() == "b_empty-(sigma-)"
    assert words[1].failure and words[2].value.word() == "b_empty+(sigma+)"
    assert not summarize_pcot_series(words, state="cot").transitions
    def known_disk(time, snapshot):
        if time == .5:
            raise ValueError("degenerate field")
        assert np.all(snapshot.u == (y if time == 0 else -y))
        return replace(A, orientation=1 if time == 0 else -1)
    measured = list(series.pcot_frames(known_disk, series_id="run", convention="known H"))
    summary = summarize_pcot_series(measured)
    assert summary.states == (A, replace(A, orientation=-1))
    assert summary.observations[1].failure == "degenerate field"
    with pytest.raises(TypeError, match="DiskPCOT"):
        list(series.pcot_frames(lambda t, f: words[0].value, series_id="run", convention="H"))


def test_positive_h0_pairs_of_pruned_merge_tree_are_exactly_the_long_bars():
    from vectorfield.topology.persistence import lower_star_h0

    # A balanced 16-leaf tree, with increasing rational merge heights. This
    # contains short branches attached to other finite branches.
    heights = [F(i, 16) for i in range(16)]
    edges = []
    generation = list(range(16))
    while len(generation) > 1:
        parents = []
        for a, b in zip(generation[::2], generation[1::2]):
            p = len(heights)
            heights.append(F(p, 8))
            edges.extend(((a, p), (b, p)))
            parents.append(p)
        generation = parents
    boundary = len(heights)
    heights.append(F(7))
    edges.append((generation[0], boundary))
    tree = DiskPCOT(tuple(heights), tuple(edges), boundary)
    pairs = lower_star_h0(tree.heights, tree.edges).finite_pairs
    for threshold in {F(0), F(20), *(F(p.persistence) for p in pairs)}:
        result = simplify_disk(tree, threshold)
        reduced = lower_star_h0(result.tree.heights, result.tree.edges)
        assert sorted((p.birth, p.death) for p in reduced.finite_pairs) == sorted(
            (p.birth, p.death) for p in pairs if p.persistence > threshold)
