"""Connection-preserving bars, their information loss, and their reconstruction."""

import json
import unittest
from dataclasses import replace
from fractions import Fraction as F
from itertools import permutations

from vectorfield.topology.branch_display import (
    BranchDisplay,
    decompose_branches,
    pd_collision_examples,
    reconstruct_from_atoms,
    reconstruct_tree,
)
from vectorfield.topology.examples.complex_flow import make_complex_flow
from vectorfield.topology.orbit_tree import OrbitTree


def reduced_signature(tree):
    children = tree.children
    signatures = {}
    for v in sorted(range(len(tree.heights)), key=tree.heights.__getitem__):
        kids = tuple(sorted(signatures[c] for c in children[v]))
        if len(kids) == 1 and v != tree.boundary:
            signatures[v] = kids[0]
        else:
            signatures[v] = (tree.heights[v], kids)
    return tree.orientation, signatures[tree.boundary]


class BranchDisplayTests(unittest.TestCase):
    def test_equal_pd_different_cot_and_parent_connections(self):
        comb, balanced = pd_collision_examples()
        left, right = map(decompose_branches, (comb, balanced))
        self.assertEqual(left.finite_pairs(), ((F(1), F(6)), (F(2), F(5)), (F(3), F(4))))
        self.assertEqual(left.finite_pairs(), right.finite_pairs())
        self.assertNotEqual(comb.decode_interior_word(), balanced.decode_interior_word())
        self.assertNotEqual([b.parent_survivor for b in left.branches],
                            [b.parent_survivor for b in right.branches])
        for source, display in ((comb, left), (balanced, right)):
            self.assertEqual(reduced_signature(source), reduced_signature(reconstruct_tree(display)))

    def test_source_edges_partition_and_each_path_is_connected(self):
        for source in pd_collision_examples():
            display = decompose_branches(source)
            all_edges = []
            for branch in display.branches:
                self.assertEqual(branch.source_edges,
                                 tuple(zip(branch.source_vertices, branch.source_vertices[1:])))
                self.assertEqual(source.heights[branch.source_vertices[0]], branch.birth)
                self.assertEqual(source.heights[branch.source_vertices[-1]], branch.display_end)
                all_edges.extend(branch.source_edges)
            self.assertEqual(sorted(all_edges), list(source.edges))

    def test_reconstruction_uses_no_source_paths(self):
        for source in pd_collision_examples():
            display = decompose_branches(source)
            clean = replace(display, branches=tuple(replace(b, source_vertices=(), source_edges=())
                                                     for b in display.branches))
            self.assertEqual(reduced_signature(source), reduced_signature(reconstruct_tree(clean)))

    def test_regular_subdivisions_are_removed_and_not_mistaken_for_deaths(self):
        source = OrbitTree((0, F(1, 4), F(1, 2), 1, 2),
                           ((0, 1), (1, 3), (2, 3), (3, 4)), 4)
        display = decompose_branches(source)
        result = reconstruct_tree(display)
        self.assertEqual(len(result.heights), 4)
        self.assertEqual(display.finite_pairs(), ((F(1, 2), F(1)),))
        self.assertEqual(reduced_signature(result), reduced_signature(source))

    def test_relabeling_cannot_change_bars_or_parents(self):
        source = OrbitTree((0, F(1, 4), F(1, 2), 1, 2, 3),
                           ((0, 3), (1, 3), (3, 4), (2, 4), (4, 5)), 5)
        def semantic(display):
            return [(b.id, b.birth, b.death, b.parent_survivor, b.attachment_height)
                    for b in display.branches]
        expected = semantic(decompose_branches(source))
        for permutation in permutations(range(6)):
            display = decompose_branches(source.relabel(permutation))
            self.assertEqual(semantic(display), expected)
            self.assertEqual(reduced_signature(reconstruct_tree(display)), reduced_signature(source))

    def test_equal_leaf_births_are_explicitly_rejected(self):
        source = OrbitTree((0, 0, 1, 2), ((0, 2), (1, 2), (2, 3)), 3)
        with self.assertRaisesRegex(ValueError, "equal leaf births"):
            decompose_branches(source)

    def test_multiway_merge_is_not_resolved_into_binary_events(self):
        source = OrbitTree((0, 1, 2, 3, 4), ((0, 3), (1, 3), (2, 3), (3, 4)), 4)
        result = reconstruct_tree(decompose_branches(source))
        self.assertEqual(reduced_signature(source), reduced_signature(result))
        self.assertIn(3, [len(kids) for kids in result.children])

    def test_essential_bar_cap_is_not_finite_death_and_orientation_is_retained(self):
        source = OrbitTree((0, 2), ((0, 1),), 1, -1)
        display = decompose_branches(source)
        branch, = display.branches
        self.assertIsNone(branch.death)
        self.assertIsNone(branch.lifetime)
        self.assertEqual(branch.display_end, F(2))
        self.assertEqual(display.finite_pairs(), ())
        self.assertEqual(reconstruct_tree(display).orientation, -1)
        payload = json.loads(json.dumps(display.to_dict()))
        self.assertIsNone(payload["branches"][0]["death"])
        self.assertEqual(payload["branches"][0]["display_end"], "2")

    def test_invalid_attachments_are_rejected_without_provenance_checks(self):
        good = decompose_branches(pd_collision_examples()[0])
        branch = good.branches[-1]
        bad = [replace(branch, parent_survivor=branch.id),
               replace(branch, parent_survivor=99),
               replace(branch, attachment_height=F(5)),
               replace(branch, death=4.0),
               replace(branch, birth=0.0),
               replace(branch, display_end=F(3))]
        for changed in bad:
            with self.subTest(branch=changed), self.assertRaises(ValueError):
                reconstruct_tree(replace(good, branches=good.branches[:-1] + (changed,)))
        with self.assertRaises(ValueError):
            reconstruct_tree(BranchDisplay((), F(7), 1))

    def test_depth_first_rows_cover_all_branches_and_keep_subtrees_together(self):
        comb, balanced = map(decompose_branches, pd_collision_examples())
        self.assertEqual(comb.depth_first_order(), (0, 1, 2, 3))
        self.assertEqual(balanced.depth_first_order(), (0, 3, 1, 2))
        for display in (comb, balanced):
            self.assertEqual(set(display.depth_first_order()), set(range(4)))

    def test_numeric_atoms_distinguish_the_pd_collision(self):
        first, second = pd_collision_examples()
        left = decompose_branches(first).to_numeric_atoms()
        right = decompose_branches(second).to_numeric_atoms()
        self.assertEqual([(a["birth"], a["death"]) for a in left["finite_atoms"]],
                         [(a["birth"], a["death"]) for a in right["finite_atoms"]])
        self.assertNotEqual(left["finite_atoms"], right["finite_atoms"])
        for source, atoms in ((first, left), (second, right)):
            self.assertEqual(reduced_signature(reconstruct_from_atoms(atoms)),
                             reduced_signature(source))

    def test_numeric_atoms_reconstruct_128_wells_after_json_without_provenance(self):
        source = make_complex_flow(128).tree
        display = decompose_branches(source)
        display = replace(display, branches=tuple(replace(b, source_vertices=(), source_edges=())
                                                  for b in display.branches))
        payload = json.loads(json.dumps(display.to_numeric_atoms()))
        self.assertEqual(len(payload["finite_atoms"]), 127)
        self.assertEqual(set(payload), {"schema", "finite_atoms", "essential",
                                       "boundary_height", "orientation"})
        self.assertTrue(all(set(atom) == {"birth", "death", "parent_birth"}
                            for atom in payload["finite_atoms"]))
        self.assertEqual(reduced_signature(reconstruct_from_atoms(payload)),
                         reduced_signature(source))

    def test_numeric_atom_order_has_no_semantic_role(self):
        source = pd_collision_examples()[1]
        payload = decompose_branches(source).to_numeric_atoms()
        for ordering in permutations(payload["finite_atoms"]):
            changed = dict(payload, finite_atoms=list(ordering))
            self.assertEqual(reduced_signature(reconstruct_from_atoms(changed)),
                             reduced_signature(source))

    def test_numeric_atom_schema_and_inexact_values_are_rejected(self):
        good = decompose_branches(pd_collision_examples()[0]).to_numeric_atoms()
        def copy():
            return json.loads(json.dumps(good))
        bad_payloads = []
        for field, value in (("schema", "unknown"), ("finite_atoms", ()),
                             ("orientation", True), ("orientation", 0),
                             ("boundary_height", 7.0), ("boundary_height", "7.0"),
                             ("boundary_height", "7/1"), ("boundary_height", "1/0"),
                             ("boundary_height", "nan"), ("boundary_height", "6")):
            bad_payloads.append(dict(copy(), **{field: value}))
        changed = copy()
        changed["source_tree"] = {}
        bad_payloads.append(changed)
        changed = copy()
        changed["essential"]["death"] = "7"
        bad_payloads.append(changed)
        changed = copy()
        changed["finite_atoms"][0]["id"] = 1
        bad_payloads.append(changed)
        for field, value in (("birth", "2"), ("birth", "0"), ("birth", 1),
                             ("death", None), ("death", "0"),
                             ("parent_birth", "99"), ("parent_birth", "1"),
                             ("parent_birth", "3")):
            changed = copy()
            changed["finite_atoms"][0][field] = value
            bad_payloads.append(changed)
        for payload in bad_payloads:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                reconstruct_from_atoms(payload)

    def test_numeric_atoms_keep_large_exact_heights_cap_and_orientation(self):
        base = 10**150
        source = OrbitTree((base, base + F(1, 7), base + F(2, 7), base + F(3, 7)),
                           ((0, 1), (1, 2), (2, 3)), 3, -1)
        payload = decompose_branches(source).to_numeric_atoms()
        self.assertEqual(payload["finite_atoms"], [])
        self.assertIsNone(payload["essential"]["death"])
        restored = reconstruct_from_atoms(payload)
        self.assertEqual(restored.orientation, -1)
        self.assertEqual(restored.heights[restored.boundary], base + F(3, 7))
        self.assertEqual(reduced_signature(restored), reduced_signature(source))


if __name__ == "__main__":
    unittest.main()
