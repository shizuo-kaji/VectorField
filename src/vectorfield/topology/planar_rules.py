"""The fixed local substitutions of UGC20210119, Theorem 4.1.

H labels heteroclinic transitions and P labels boundary pinching transitions. B1, B2, …
are the numbered regions of the drawings and *S1, *S2, … are their numbered
ordered boundary arcs (possibly empty). Signs in one row vary together.
The matcher supplies the surrounding word, rotations of cyclic slots, and
exchange of the two equal-sign lobes of a b saddle.
"""

from collections.abc import Iterator

# Bounded heteroclinic transitions. A beta cycle can be read starting at any
# chosen c, whereas the boundary list below a c has two distinguished ends.
_BOUNDED = (
    ("H01", "b±±(B1,b±±(B2,B3))", "b±±(b±±(B1,B2),B3)"),
    ("H02", "b±±(B1,b±∓(B2,B3))", "b±∓(b±±(B1,B2),B3)"),
    ("H03", "b±∓(b±∓(B2,B3),B1)", "b±∓(b±∓(B2,B1),B3)"),
    ("H04", "b±∓(b±∓(B3,B2),B1)", "b±∓(B3,b∓∓(B1,B2))"),
    ("H05", "b±∓(B3,b∓±(B2,B1))", "b±∓(b±±(B1,B3),B2)"),
    # Guide Fig. 2 attaches this loop to b+-(b+-,sigma-). The explicit
    # Thm. 4.1 rule and both stable resolutions in author Fig. 37 (p. 40)
    # instead put B1 and B3 into two equal-sign lobes of a b±±.
    ("H06", "b±∓(b±±(B1,B3),B2)", "b±∓(b±±(B1,B3),B2)"),
    ("H07", "b±±(beta±([*S1,c±(B3,[*S2])]),B4)",
     "beta±([*S1,c±(b±±(B3,B4),[*S2])])"),
    ("H08", "b±∓(beta±([c±(B2,[*S3]),*S4]),B1)",
     "beta±([c±(b±∓(B2,B1),[*S3]),*S4])"),
    ("H09", "b±∓(B4,beta∓([c∓(B1,[*S2]),*S3]))",
     "b±∓(beta±([c±(B4,[*S3]),*S2]),B1)"),
    ("H10", "beta±([*S1,c±(beta±([*S3,c±(B5,[*S4])]),[*S2])])",
     "beta±([*S3,c±(beta±([*S1,c±(B5,[*S2])]),[*S4])])"),
    ("H11", "c±(b±∓(B1,B2),[*S6,c∓(B4,[*S5]),*S3])",
     "c±(B1,[*S6,c∓(b∓∓(B2,B4),[*S5]),*S3])"),
    ("H12", "c±(b±±(B1,B2),[*S6,c∓(B4,[*S5]),*S3])",
     "c±(B1,[*S6,c∓(b∓±(B4,B2),[*S5]),*S3])"),
    ("H13", "c±(B1,[*S7,c∓(beta∓([*S2,c∓(B5,[*S3])]),[*S6]),*S4])",
     "c±(beta±([c±(B1,[*S2]),*S3]),[*S7,c∓(B5,[*S6]),*S4])"),
    ("H14", "b±∓(beta±([c±(B1,[*S2]),*S3,c±(B4,[*S5]),*S6]),B7)",
     "beta±([c±(b±±(B1,B4),[*S2,c∓(B7,[*S3]),*S5]),*S6])"),
    ("H15", "c±(b±±(B1,B2),[*S9,c∓(B7,[*S8]),*S6,c∓(B4,[*S5]),*S3])",
     "c±(B1,[*S9,c∓(b∓∓(B4,B7),[*S8,c±(B2,[*S6]),*S5]),*S3])"),
)


# Exterior heteroclinic transitions. In particular a2 always has its
# positive list first, even when the selected region occurs on the minus arc.
_EXTERIOR = (
    ("H18", "[a±(B1),a±(B2)]", "[a±(B2),a±(B1)]"),
    ("H19", "[a±(B1),a∓(B2)]", "[a∓(B2),a±(B1)]"),
    ("H20", "[a-(B1),a+(B2)]", "[a-(B1),a+(B2)]"),
    ("H21", "[a±(B1),a±(B2)]", "[a±(b±±(B1,B2))]"),
    ("H22", "[a-(B1),a+(B2)]", "[a-(b-+(B1,B2))]"),
    ("H22", "[a-(B1),a+(B2)]", "[a+(b+-(B2,B1))]"),
    # The two diagrams in the authors' Fig. 45 attach the incoming lobe to
    # opposite ends of the selected boundary arc (regions 2 and 5).
    ("H23", "[a-(B1),a2([*S2,c+(B3,[*S6]),*S5],[*S4])]",
     "[a2([*S2],[*S6,c-(B1,[*S5]),*S4]),a+(B3)]"),
    ("H23", "[a-(B1),a2([*S2,c+(B3,[*S6]),*S5],[*S4])]",
     "[a2([*S5],[*S4,c-(B1,[*S2]),*S6]),a+(B3)]"),
    ("H24", "[a2([*S1],[*S2]),a2([*S3],[*S4])]",
     "[a2([*S3],[*S4]),a2([*S1],[*S2])]"),
    # Figure 53 displays the same pair of stable words for H25 and H26.
    ("H25", "[a±(B1),a2([*S2],[*S3])]", "[a2([*S2],[*S3]),a±(B1)]"),
    ("H26", "[a±(B1),a2([*S2],[*S3])]", "[a2([*S2],[*S3]),a±(B1)]"),
    ("H27", "[a2([*S1],[*S2]),a+(B3)]", "[a+(beta+([*S1,c+(B3,[*S2])]))]"),
    ("H27", "[a-(B1),a2([*S2],[*S3])]", "[a-(beta-([c-(B1,[*S2]),*S3]))]"),
    ("H28", "[a+(B1),a2([*S5,c+(B2,[*S3]),*S4],[*S6])]",
     "[a2([*S5,c+(b++(B1,B2),[*S3]),*S4],[*S6])]"),
    ("H28", "[a2([*S1],[*S2,c-(B5,[*S4]),*S3]),a-(B6)]",
     "[a2([*S1],[*S2,c-(b--(B5,B6),[*S4]),*S3])]"),
    ("H29", "[a-(B1),a2([*S5,c+(B2,[*S3]),*S4],[*S6])]",
     "[a2([*S5,c+(b+-(B2,B1),[*S3]),*S4],[*S6])]"),
    ("H29", "[a2([*S1],[*S2,c-(B5,[*S4]),*S3]),a+(B6)]",
     "[a2([*S1],[*S2,c-(b-+(B5,B6),[*S4]),*S3])]"),
    ("H30", "[a2([*S1],[*S2]),a2([*S6,c+(B3,[*S4]),*S5],[*S7])]",
     "[a2([*S6,c+(beta+([*S1,c+(B3,[*S2])]),[*S4]),*S5],[*S7])]"),
    ("H30", "[a2([*S1],[*S2,c-(B5,[*S4]),*S3]),a2([*S6],[*S7])]",
     "[a2([*S1],[*S2,c-(beta-([c-(B5,[*S6]),*S7]),[*S4]),*S3])]"),
    ("H31", "[a-(B1),a2([*S8,c+(B5,[*S6]),*S2,c+(B3,[*S4]),*S7],[*S9])]",
     "[a2([*S8,c+(b++(B3,B5),[*S6,c-(B1,[*S2]),*S4]),*S7],[*S9])]"),
    ("H31", "[a2([*S9],[*S7,c-(B3,[*S4]),*S2,c-(B5,[*S6]),*S8]),a+(B1)]",
     "[a2([*S9],[*S7,c-(b--(B3,B5),[*S4,c+(B1,[*S2]),*S6]),*S8])]"),
)


_PINCHING = (
    ("P01", "beta±([*S1,c±(B2,[])])", "b±±(beta±([*S1]),B2)"),
    # Fig. 59 (p. 59): hole 1 is still present inside the opposite-sign lobe.
    ("P02", "beta±([c±(B2,[*S1])])", "b±∓(B2,beta∓([*S1]))"),
    ("P03", "c±(B1,[*S4,c∓(B2,[]),*S3])", "c±(b±∓(B1,B2),[*S4,*S3])"),
    ("P04", "[c±(b±±(B2,B1),[*S4,*S3])]", "[c±(B2,[*S4]),c±(B1,[*S3])]"),
    ("P05", "beta±([*S1,c±(B5,[*S2,c∓(B4,[*S3])])])",
     "b±∓(beta±([*S1,c±(B5,[*S2]),*S3]),B4)"),
    ("P06", "beta±([*S1,c±(B5,[c∓(B4,[*S3]),*S2])])",
     "b±∓(beta±([*S1,*S3,c±(B5,[*S2])]),B4)"),
    # Guide pp. 9–10 and author Fig. 59, p. 61: L singles out the last
    # child of the inner list, R the first. Region 3 is the B lobe of c∓.
    ("P07", "c±(B1,[*S7,c∓(B3,[*S6,c±(B4,[*S5])]),*S2])",
     "c±(b±±(B4,B1),[*S7,c∓(B3,[*S6]),*S5,*S2])"),
    ("P08", "c±(B1,[*S7,c∓(B3,[c±(B4,[*S5]),*S6]),*S2])",
     "c±(b±±(B1,B4),[*S7,*S5,c∓(B3,[*S6]),*S2])"),
    ("P09", "[a2([*S1],[])]", "[a+(beta+([*S1]))]"),
    ("P09", "[a2([],[*S1])]", "[a-(beta-([*S1]))]"),
    ("P10", "[a2([*S3,c+(B1,[]),*S2],[*S4])]",
     "[a+(B1),a2([*S3,*S2],[*S4])]"),
    ("P10", "[a2([*S1],[*S2,c-(B4,[]),*S3])]",
     "[a2([*S1],[*S2,*S3]),a-(B4)]"),
    ("P11", "[a2([*S3,c+(B1,[*S2])],[*S4])]",
     "[a2([*S3],[*S2,*S4]),a+(B1)]"),
    ("P11", "[a2([*S1],[*S2,c-(B4,[*S3])])]",
     "[a-(B4),a2([*S3,*S1],[*S2])]"),
    ("P12", "[a2([c+(B1,[*S2]),*S3],[*S4])]",
     "[a2([*S3],[*S4,*S2]),a+(B1)]"),
    ("P12", "[a2([*S1],[c-(B4,[*S3]),*S2])]",
     "[a-(B4),a2([*S1,*S3],[*S2])]"),
    ("P13", "[a2([*S5,c+(B1,[*S4,c-(B2,[*S3])]),*S6],[*S7])]",
     "[a-(B2),a2([*S5,c+(B1,[*S4]),*S3,*S6],[*S7])]"),
    ("P13", "[a2([*S1],[*S2,c-(B7,[c+(B6,[*S5]),*S4]),*S3])]",
     "[a2([*S1],[*S2,*S5,c-(B7,[*S4]),*S3]),a+(B6)]"),
    ("P14", "[a2([*S6,c+(B1,[c-(B2,[*S3]),*S4]),*S5],[*S7])]",
     "[a-(B2),a2([*S6,*S3,c+(B1,[*S4]),*S5],[*S7])]"),
    ("P14", "[a2([*S7],[*S6,c-(B2,[*S5,c+(B3,[*S4])]),*S1])]",
     "[a2([*S7],[*S6,c-(B2,[*S5]),*S4,*S1]),a+(B3)]"),
)


def fixed_rules() -> Iterator[tuple[str, str, str]]:
    """Yield the signed local substitutions with their audit family IDs."""
    for family, left, right in (*_BOUNDED, *_EXTERIOR, *_PINCHING):
        if "±" in left:
            for same, opposite in (("+", "-"), ("-", "+")):
                signs = str.maketrans({"±": same, "∓": opposite})
                yield family, left.translate(signs), right.translate(signs)
        else:
            yield family, left, right
