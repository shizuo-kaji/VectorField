"""Carrier integrity, attachment geometry, and decoder-scope checks."""

import json
import unittest
from copy import deepcopy
from fractions import Fraction
from itertools import permutations, product

from vectorfield.topology.examples.ribbon import (
    doublewell_example,
    interleaved_bouquet,
    triplewell_example,
)
from vectorfield.topology.orbit_tree import OrbitTree
from vectorfield.topology.ribbon_graph import RibbonGraph
from vectorfield.topology.ribbon_orbit import (
    BandAttachment,
    CriticalRibbonFiber,
    RibbonOrbitTree,
    validate_morse_boundary_sides,
)


class RibbonOrbitCodecTests(unittest.TestCase):
    def test_json_roundtrip_preserves_exact_heights_geometry_and_attachments(self):
        cap = Fraction(10**40 + 1, 10**40)
        for factory in (doublewell_example, triplewell_example):
            for orientation in (-1, 1):
                original = factory(boundary_height=cap, orientation=orientation).orbit
                data = json.loads(json.dumps(original.to_dict()))
                restored = RibbonOrbitTree.from_dict(data)
                self.assertEqual(restored, original)
                self.assertEqual(restored.tree.heights[-1], cap)
                self.assertEqual(restored.compact_records(), original.compact_records())

    def test_schema_rejects_missing_extra_and_wrong_nested_fields(self):
        source = doublewell_example().orbit.to_dict()
        corruptions = []
        for path in ((), ("tree",), ("fibers", 0), ("fibers", 0, "ribbon"),
                     ("fibers", 0, "attachments", 0)):
            for operation in ("remove", "extra"):
                data = deepcopy(source)
                target = data
                for key in path:
                    target = target[key]
                if operation == "remove":
                    target.pop(next(iter(target)))
                else:
                    target["cached_cot"] = "b--{sigma_-,sigma_-}"
                corruptions.append(data)
        for data in corruptions:
            with self.subTest(data=data), self.assertRaises(ValueError):
                RibbonOrbitTree.from_dict(data)
        for key, value in (("schema", "future-schema"), ("fibers", {})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                RibbonOrbitTree.from_dict({**source, key: value})

    def test_serialized_carrier_does_not_cache_cot_word_or_sampled_field(self):
        carrier = doublewell_example().orbit
        serialized = json.dumps(carrier.to_dict())
        self.assertNotIn(carrier.decode_interior_word(), serialized)
        self.assertNotIn("sigma_-", serialized)
        self.assertNotIn("hamiltonian", serialized)
        self.assertNotIn("samples", serialized)
        restored = RibbonOrbitTree.from_dict(json.loads(serialized))
        self.assertEqual(restored.decode_interior_word(), "b--{sigma_-,sigma_-}")

    def test_all_24_dart_relabelings_transport_attachment_boundaries(self):
        original = doublewell_example().orbit
        original_fiber, = original.fibers
        for mapping in permutations(range(4)):
            renamed_fiber = original_fiber.relabel_darts(mapping)
            renamed = RibbonOrbitTree(original.tree, (renamed_fiber,))
            self.assertEqual(renamed.decode_interior_word(), original.decode_interior_word())
            self.assertEqual(renamed_fiber.ribbon.canonical_signature(),
                             original_fiber.ribbon.canonical_signature())
            for attachment in original_fiber.attachments:
                old_walk = next(w for w in original_fiber.ribbon.boundary_cycles()
                                if attachment.boundary_dart in w)
                new_attachment = next(a for a in renamed_fiber.attachments
                                      if a.band == attachment.band)
                new_walk = next(w for w in renamed_fiber.ribbon.boundary_cycles()
                                if new_attachment.boundary_dart in w)
                self.assertEqual(set(new_walk), {mapping[d] for d in old_walk})
            inverse = tuple(mapping.index(i) for i in range(4))
            self.assertEqual(renamed_fiber.relabel_darts(inverse), original_fiber)

    def test_any_representative_of_the_same_boundary_has_same_meaning(self):
        original = doublewell_example().orbit
        fiber, = original.fibers
        # Outer boundary is the walk (0,2); the representative is not a port ID.
        alternate = CriticalRibbonFiber(fiber.vertex, fiber.ribbon, (
            BandAttachment(0, 1), BandAttachment(1, 3), BandAttachment(2, 2),
        ))
        changed = RibbonOrbitTree(original.tree, (alternate,))
        self.assertEqual(changed.boundary_sides(alternate), original.boundary_sides(fiber))
        self.assertEqual(changed.compact_records(), original.compact_records())
        self.assertEqual(changed.decode_interior_word(), original.decode_interior_word())


class RibbonOrbitGeometryTests(unittest.TestCase):
    def setUp(self):
        self.orbit = doublewell_example().orbit
        self.fiber, = self.orbit.fibers

    def test_missing_and_duplicate_critical_fibers_are_rejected(self):
        for fibers in ((), (self.fiber, self.fiber)):
            with self.assertRaisesRegex(ValueError, "exactly one ribbon"):
                RibbonOrbitTree(self.orbit.tree, fibers)

    def test_absent_band_or_dart_is_rejected(self):
        for attachment in (BandAttachment(999, 1), BandAttachment(0, 999)):
            changed = CriticalRibbonFiber(2, self.fiber.ribbon,
                                          (attachment,) + self.fiber.attachments[1:])
            with self.assertRaisesRegex(ValueError, "absent band or dart"):
                RibbonOrbitTree(self.orbit.tree, (changed,))

    def test_missing_duplicate_boundary_and_duplicate_band_are_rejected(self):
        invalid = (
            self.fiber.attachments[:-1],
            (BandAttachment(0, 1), BandAttachment(1, 1), BandAttachment(2, 0)),
            (BandAttachment(0, 1), BandAttachment(0, 3), BandAttachment(2, 0)),
        )
        for attachments in invalid:
            with self.subTest(attachments=attachments), self.assertRaises(ValueError):
                RibbonOrbitTree(self.orbit.tree, (
                    CriticalRibbonFiber(2, self.fiber.ribbon, attachments),
                ))

    def test_swapping_upper_and_lower_bands_breaks_sector_alternation(self):
        attachments = (BandAttachment(0, 0), BandAttachment(1, 3), BandAttachment(2, 1))
        with self.assertRaisesRegex(ValueError, "sectors must alternate"):
            RibbonOrbitTree(self.orbit.tree, (CriticalRibbonFiber(2, self.fiber.ribbon, attachments),))

    def test_nonincident_band_is_not_an_attachment(self):
        tree = OrbitTree((0, 0, Fraction(1, 4), 0, Fraction(1, 2), 1),
                         ((0, 2), (1, 2), (2, 4), (3, 4), (4, 5)), 5)
        second = CriticalRibbonFiber(4, self.fiber.ribbon, (
            BandAttachment(2, 1), BandAttachment(3, 3), BandAttachment(4, 0),
        ))
        RibbonOrbitTree(tree, (self.fiber, second))  # establishes a valid two-fiber carrier
        first = CriticalRibbonFiber(2, self.fiber.ribbon, (
            BandAttachment(3, 1), BandAttachment(1, 3), BandAttachment(2, 0),
        ))
        with self.assertRaisesRegex(ValueError, "not incident"):
            RibbonOrbitTree(tree, (first, second))

    def test_disconnected_graph_cannot_be_one_critical_level_component(self):
        ribbon = RibbonGraph((1, 0, 3, 2, 5, 4, 7, 6), (1, 2, 3, 0, 5, 6, 7, 4))
        with self.assertRaisesRegex(ValueError, "connected ribbon"):
            RibbonOrbitTree(self.orbit.tree, (CriticalRibbonFiber(2, ribbon, self.fiber.attachments),))

    def test_interleaved_bouquet_is_not_a_disk_morse_fiber(self):
        ribbon = interleaved_bouquet()
        with self.assertRaisesRegex(ValueError, "genus zero"):
            RibbonOrbitTree(self.orbit.tree, (CriticalRibbonFiber(2, ribbon, self.fiber.attachments),))
        for side in (-1, 1):
            with self.assertRaisesRegex(ValueError, "sectors must alternate"):
                validate_morse_boundary_sides(ribbon, (side,))

    def test_boundary_coloring_has_exactly_two_global_sign_choices(self):
        # A Duffing figure-eight has two compatible checkerboard colorings.
        valid = []
        for signs in product((-1, 1), repeat=3):
            try:
                validate_morse_boundary_sides(self.fiber.ribbon, signs)
            except ValueError:
                continue
            valid.append(signs)
        self.assertEqual(valid, [(-1, 1, 1), (1, -1, -1)])

    def test_non_morse_valency_is_rejected_even_with_boundary_signs(self):
        annulus = RibbonGraph((1, 0), (1, 0))
        with self.assertRaisesRegex(ValueError, "four-valent"):
            validate_morse_boundary_sides(annulus, (1, -1))

    def test_equal_saddle_fiber_is_preserved_without_binary_decoding(self):
        carrier = triplewell_example().orbit
        self.assertEqual(len(carrier.fibers), 1)
        self.assertEqual(len(carrier.fibers[0].ribbon.vertex_cycles()), 2)
        self.assertEqual(carrier.boundary_sides(carrier.fibers[0]), (1, -1, -1, -1))
        self.assertEqual(carrier.compact_records()[0]["saddles"], 2)
        with self.assertRaisesRegex(ValueError, "nonbinary"):
            carrier.decode_interior_word()
        restored = RibbonOrbitTree.from_dict(json.loads(json.dumps(carrier.to_dict())))
        self.assertEqual(restored, carrier)


if __name__ == "__main__":
    unittest.main()
