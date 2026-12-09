import math
import unittest
from dataclasses import replace
from fractions import Fraction

from vectorfield.topology.attachment_code import AttachmentCode
from vectorfield.topology.branch_display import pd_collision_examples
from vectorfield.topology.disk_pcot import DiskPCOT
from vectorfield.topology.examples.complex_flow import make_complex_flow


def disk(tree):
    return DiskPCOT(tree.heights, tree.edges, tree.boundary, tree.orientation)


class TestAttachmentCode(unittest.TestCase):
    def test_pd_collision_stays_distinct(self):
        trees = [disk(t) for t in pd_collision_examples()]
        codes = [AttachmentCode.from_disk(t) for t in trees]
        self.assertEqual(codes[0].pairs, codes[1].pairs)
        self.assertEqual(codes[0].fiber_size, 6)
        self.assertEqual(codes[0].attachment_bits, 3)
        self.assertNotEqual(codes[0].rank, codes[1].rank)
        with self.assertRaises(ValueError):
            AttachmentCode.from_payload(codes[0].pairs, 0, 7, 1, bytes([6]))
        with self.assertRaises(ValueError):
            AttachmentCode.from_payload(codes[0].pairs, 0, 7, 1, bytes([0, 1]))
        for tree, code in zip(trees, codes):
            self.assertEqual(
                code.to_disk().decode_boundary_cut_word(), tree.decode_boundary_cut_word()
            )

    def test_nested_and_interleaved_barcodes(self):
        for pairs, expected in [
            (tuple((i, 12 - i) for i in range(1, 6)), math.factorial(5)),
            (((4, 7), (1, 5), (2, 3)), 2),
        ]:
            base = AttachmentCode(pairs, 0, 13, -1, 0)
            self.assertEqual(base.fiber_size, expected)
            for rank in range(expected):
                code = replace(base, rank=rank)
                self.assertEqual(AttachmentCode.from_disk(code.to_disk()), code)
            with self.assertRaises(ValueError):
                replace(base, rank=expected)

    def test_zero_side_bits_and_regular_vertices(self):
        h = (0, Fraction(13, 11), 3)
        tree = DiskPCOT(h, ((0, 1), (1, 2)), 2)
        code = AttachmentCode.from_disk(tree)
        self.assertEqual(code.attachment_bits, 0)
        self.assertEqual(code.attachment_payload(), b"")
        with self.assertRaises(ValueError):
            AttachmentCode.from_payload((), 0, 3, 1, b"\x00")
        self.assertEqual(code.to_disk().heights, (0, 3))
        self.assertEqual(code.to_disk().decode_boundary_cut_word(), tree.decode_boundary_cut_word())

    def test_reject_non_generic_or_mixed_orientation(self):
        for pairs in [((1, 3), (2, 3)), ((1, 3), (3, 5)), ((0, 3),)]:
            with self.assertRaises(ValueError):
                AttachmentCode(pairs, 0, 7, 1, 0)
        with self.assertRaises(ValueError):
            AttachmentCode((), 0, 1, 1, True)
        with self.assertRaises(ValueError):
            AttachmentCode((), 0, 1, 0, 0)
        mixed = DiskPCOT((0, 0, -3, 3, -2, 2), ((0, 5), (4, 1), (2, 4), (5, 3), (4, 5)), 0)
        with self.assertRaises(ValueError):
            AttachmentCode.from_disk(mixed)

    def test_same_diagram_and_cut_word_with_different_accessibility(self):
        pairs = ((1, 9), (2, 8), (3, 7), (4, 6))
        energy = Fraction(15, 2)
        words = []
        for rank, expected in ((10, [1, 2, 2]), (8, [1, 1, 3])):
            tree = AttachmentCode(pairs, 0, 10, 1, rank).to_disk()
            words.append(tree.decode_boundary_cut_word())
            parent = dict(tree.edges)
            leaves = set(parent) - set(parent.values())
            counts = {}
            for leaf in leaves:
                head = leaf
                while tree.heights[parent[head]] < energy:
                    head = parent[head]
                counts[head] = counts.get(head, 0) + 1
            self.assertEqual(sorted(counts.values()), expected)
        self.assertEqual(words[0], words[1])

    def test_known_128_well_case(self):
        source = disk(make_complex_flow(128).tree)
        code = AttachmentCode.from_disk(source)
        payload = code.attachment_payload()
        self.assertEqual(len(payload), 81)
        self.assertEqual(
            AttachmentCode.from_payload(
                code.pairs, code.essential_birth, code.boundary_height, code.orientation, payload
            ),
            code,
        )
        self.assertEqual(AttachmentCode.from_disk(code.to_disk()), code)
        self.assertEqual(
            code.to_disk().decode_boundary_cut_word(), source.decode_boundary_cut_word()
        )
