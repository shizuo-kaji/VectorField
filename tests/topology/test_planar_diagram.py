"""Recover words from saddle incidence, signed bands and boundary endpoint order."""

import unittest

from vectorfield.topology.planar_cot import parse_planar_word
from vectorfield.topology.planar_diagram import decode_planar_diagram, figure10_diagram


def diagram(root, **regions):
    return {"schema": "planar-saddle-diagram-v1", "root": root, "regions": regions}


def center(sign):
    return {"kind": "center", "sign": sign}


def boundary(sign, walk=None):
    return {"kind": "boundary", "sign": sign, "walk": walk or []}


def caps(*names):
    return [event for name in names for event in (["enter", name], ["leave", name])]


class DiagramTests(unittest.TestCase):
    def check(self, data, expected):
        self.assertEqual(decode_planar_diagram(data), parse_planar_word(expected))

    def test_figure_ten_uses_the_two_external_features_in_order(self):
        data = figure10_diagram()
        self.check(data, "a2(c-(b--,c+))·a+")
        data["root"]["strips"].reverse()
        self.check(data, "a+·a2(c-(b--,c+))")

    def test_all_root_types_and_periodic_band_directions(self):
        for sign, reverse in (("+", "-"), ("-", "+")):
            with self.subTest(sign=sign):
                self.check(diagram({"kind": "open_disk", "region": "x"}, x=center(sign)),
                           f"b_empty{sign}(sigma{sign})")
                self.check(diagram({"kind": "closed_disk", "sign": sign, "region": "x",
                                    "walk": caps("w")}, x=center(sign), w=center(reverse)),
                           f"beta_empty{reverse}(sigma{sign},{{c{reverse}}})")
                self.check(diagram({"kind": "plane", "strips": [{"loop": "x"}]}, x=center(sign)),
                           f"a{sign}")
                for ids in (["x", "y"], ["y", "x"]):
                    self.check(diagram({"kind": "sphere", "sides": ids}, x=center(sign), y=center(reverse)),
                               "b_empty(sigma+,sigma-)")
        self.check(diagram({"kind": "plane", "strips": []}), "a_empty()")

    def test_saddle_types_follow_rotations_without_ordering_the_two_input_ids(self):
        root = {"kind": "open_disk", "region": "p"}
        for sign, opposite in (("+", "-"), ("-", "+")):
            for ids in (["a", "b"], ["b", "a"]):
                saddle = {"kind": "saddle", "sign": sign, "children": ids}
                self.check(diagram(root, p=saddle, a=boundary(sign), b=center(opposite)),
                           f"b_empty{sign}(b{sign}{opposite}(beta{sign}{{}},sigma{opposite}))")
                self.check(diagram(root, p=saddle, a=boundary(sign), b=center(sign)),
                           f"b_empty{sign}(b{sign}{sign}{{beta{sign}{{}},sigma{sign}}})")

    def test_nested_chords_and_two_exterior_arcs_follow_figure_nine_numbering(self):
        # In the raw CCW scan, a center cap precedes a boundary cap on both arcs.
        # The inner negative siblings are listed clockwise; the outer positive
        # siblings retain their CCW order.
        data = diagram({"kind": "plane", "strips": [{
            "positive": [["enter", "a"], *caps("b", "c"), ["leave", "a"], *caps("d")],
            "negative": caps("m", "n"),
        }]}, a=center("+"), b=center("-"), c=boundary("-"), d=boundary("+"),
                       m=center("-"), n=boundary("-"))
        self.check(data, "a2([c+(sigma+,[c-(beta-{})·c-])·c+(beta+{})],[c-·c-(beta-{})])")

    def test_cyclic_seam_can_cut_through_a_nested_cap(self):
        events = [["enter", "a"], *caps("b"), ["leave", "a"], *caps("c")]
        for offset in range(len(events)):
            ring = events[offset:] + events[:offset]
            self.check(diagram({"kind": "open_disk", "region": "p"}, p=boundary("+", ring),
                               a=center("+"), b=center("-"), c=boundary("+")),
                       "b_empty+(beta+{c+(sigma+,c-)·c+(beta+{})})")

    def test_outer_rim_and_inner_hole_have_opposite_excluded_sides(self):
        # Three distinguishable disjoint caps test cycle order, and two
        # distinguishable nested caps also test reversal of the inner line.
        events = [["enter", "a"], *caps("u", "v"), ["leave", "a"], *caps("b", "c")]
        regions = {"a": center("+"), "b": boundary("+"), "c": center("+"),
                       "u": center("-"), "v": boundary("-")}
        self.check(diagram({"kind": "open_disk", "region": "p"},
                           p=boundary("+", events), **regions),
                   "b_empty+(beta+{c+(sigma+,c-(beta-{})·c-)·c+(beta+{})·c+})")
        for offset in range(len(events)):
            ring = events[offset:] + events[:offset]
            self.check(diagram({"kind": "closed_disk", "sign": "-", "region": "p",
                                "walk": ring}, p=center("-"), **regions),
                       "beta_empty+(sigma-,{c+·c+(beta+{})·c+(sigma+,c-·c-(beta-{}))})")

    def test_dangling_crossed_reused_or_wrongly_oriented_chords_are_rejected(self):
        for events in (
            [["enter", "a"]],
            [["enter", "a"], ["enter", "b"], ["leave", "a"], ["leave", "b"]],
            caps("a", "a"),
            [["enter", "a"], ["enter", "b"], ["leave", "b"], ["leave", "a"]],
            caps("missing"),
            [["leave", "a"], ["enter", "a"]],
        ):
            with self.subTest(events=events), self.assertRaises(ValueError):
                decode_planar_diagram(diagram({"kind": "plane", "strips": [
                    {"positive": events, "negative": []}]}, a=center("+"), b=center("+")))

    def test_orphan_shared_cyclic_and_malformed_region_data_are_rejected(self):
        outer = {"kind": "open_disk", "region": "p"}
        for data in (
            diagram(outer, p={"kind": "saddle", "sign": "-", "children": ["x", "x"]}, x=center("-")),
            diagram(outer, p={"kind": "saddle", "sign": "-", "children": ["p", "x"]}, x=center("-")),
            diagram(outer, p={"kind": "saddle", "sign": "-", "children": ["x", "y"]},
                    x=center("+"), y=center("+")),
            diagram(outer, p=center("-"), orphan=center("-")),
            diagram(outer, p=center(1)),
            diagram({"kind": "sphere", "sides": ["x", "y"]}, x=center("-"), y=center("-")),
            diagram({"kind": "closed_disk", "sign": "+", "region": "p", "walk": []}, p=center("-")),
            diagram(outer, p={"kind": "unknown", "sign": "+"}),
            diagram(outer, p={"kind": "boundary", "sign": "+", "walk": ["abc"]}),
            {"schema": "planar-saddle-diagram-v1", "root": outer},
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                decode_planar_diagram(data)


if __name__ == "__main__":
    unittest.main()
