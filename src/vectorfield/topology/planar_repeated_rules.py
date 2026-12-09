"""Indexed local transitions in UGC20210119, Theorem 4.1 (Figs. 46, 57 of [10])."""

from collections.abc import Iterable, Iterator


def _seq(items: Iterable[str]) -> str:
    return "[" + ",".join(items) + "]"


def _c(sign: str, branch: str, side: list[str]) -> str:
    return f"c{sign}({branch},{_seq(side)})"


def _beta(sign: str, side: list[str]) -> str:
    return f"beta{sign}({_seq(side)})"


def _a2(positive: list[str], negative: list[str]) -> str:
    return f"a2({_seq(positive)},{_seq(negative)})"


def _sectors(indices: range, boundary: str, sign: str, attached_parity: int) -> list[str]:
    """Read successive arcs on one boundary in the indicated order.

    Sector i carries a B subtree and one C-list on each of its two walls.
    On its attached wall, c encloses the B subtree and takes that wall's
    C-list as its second argument. On the opposite wall the list is exposed.
    The two resolutions exchange the attached walls.
    """
    parts = []
    for i in indices:
        wall = f"*{boundary}{i}"
        if i % 2 == attached_parity:
            parts.append(_c(sign, f"B{i}", [wall]))
        else:
            parts.append(wall)
    return parts


def repeated_rules(n: int) -> Iterator[tuple[str, str, str]]:
    """Yield both signs of H16/17/32 and the single H33 rule for n >= 1.

    A descending range describes the top wall and an ascending range the
    bottom wall in the figures. Singleton end lists survive when n = 1.
    """
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive integer n")
    end = 2 * n
    forward = range(1, end)
    backward = range(end - 1, 0, -1)
    for sign, opposite in (("+", "-"), ("-", "+")):
        # Fig. 46 (p. 48): the printed RHS changes the outer B sign and
        # repeats/changes port labels. Use the same exterior sector 0 on
        # both sides. In the intermediate annulus cut, odd branches attach
        # to the sign boundary and even branches to the opposite boundary.
        # On switching resolutions these two boundaries exchange roles.
        # Return the root to sector 0: its B subtree is the external context,
        # its two wall lists T0/U0 remain, and sectors 1..2n-1 are explicit.
        # At n=1 this is exactly the independently drawn H10 (Fig. 41).
        lower = _beta(sign, ["*U0", *_sectors(forward, "U", sign, 1)])
        upper = _beta(sign, ["*T0", *_sectors(backward, "T", sign, 1)])
        before = _beta(sign, ["*T0", _c(sign, lower, _sectors(backward, "T", opposite, 0))])
        after = _beta(sign, ["*U0", _c(sign, upper, _sectors(forward, "U", opposite, 0))])
        yield "H16", before, after

        # The distinguished c in Fig. 46 (p. 49) opens the top wall, which
        # now has two separate exterior end lists, T0 and T(2n).
        lower = _beta(opposite, [*_sectors(backward, "U", opposite, 1), "*U0"])
        middle = _c(opposite, lower, _sectors(forward, "T", sign, 0))
        before = _c(sign, "B0", ["*T0", middle, f"*T{end}"])
        lower = _beta(sign, [_c(sign, "B0", ["*U0"]), *_sectors(backward, "U", sign, 0)])
        after = _c(sign, lower, _sectors(range(end + 1), "T", opposite, 1))
        yield "H17", before, after

    # Fig. 57 (p. 58), upper and lower outer boundaries respectively. The
    # outside through-flow fixes the order of the two resulting A elements.
    lower = _beta("-", ["*U0", *_sectors(forward, "U", "-", 1)])
    middle = _c("-", lower, _sectors(backward, "T", "+", 0))
    before = _a2(["*P"], [f"*T{end}", middle, "*T0"])
    upper = _a2(["*P"], _sectors(range(end, -1, -1), "T", "-", 1))
    lower = _a2(_sectors(forward, "U", "+", 0), ["*U0"])
    yield "H32", _seq([before]), _seq([upper, lower])

    upper = _beta("+", ["*P", *_sectors(backward, "T", "+", 1)])
    middle = _c("+", upper, _sectors(forward, "U", "-", 0))
    before = _a2(["*U0", middle, f"*U{end}"], ["*M"])
    upper = _a2(["*P"], _sectors(backward, "T", "-", 0))
    lower = _a2(_sectors(range(end + 1), "U", "+", 1), ["*M"])
    yield "H32", _seq([before]), _seq([upper, lower])

    # Both boundaries reach the exterior. All 2n B subtrees and both
    # exterior lists on each boundary occur on each side (Fig. 57, bottom).
    upper = _a2(["*T0"], _sectors(range(end + 1, 0, -1), "T", "-", 0))
    lower = _a2(_sectors(range(end + 1), "U", "+", 1), [f"*U{end + 1}"])
    new_upper = _a2(["*U0"], _sectors(range(1, end + 2), "U", "-", 0))
    new_lower = _a2(_sectors(range(end, -1, -1), "T", "+", 1), [f"*T{end + 1}"])
    yield "H33", _seq([upper, lower]), _seq([new_upper, new_lower])
