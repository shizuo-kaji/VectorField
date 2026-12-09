"""Root transpositions for the two-sided sphere cut (Yokoyama–Yokoyama, Fig. 26)."""

from collections import deque

from .planar_cot import PlanarNode


def _across(side, other, sign, opposite):
    """Move the cut from the exterior of side to one of its outgoing bands."""
    if side.symbol == "b" + sign + sign:
        left, right = side.slots[0]
        for onward, remaining in ((left, right), (right, left)):
            yield onward, PlanarNode("b" + opposite + sign, ((other,), (remaining,)))
    elif side.symbol == "b" + sign + opposite:
        (onward,), (remaining,) = side.slots
        yield onward, PlanarNode("b" + opposite + opposite, ((other, remaining),))
    elif side.symbol == "beta" + sign:
        cycle, = side.slots
        for i, attachment in enumerate(cycle):
            (onward,), inner = attachment.slots
            # The selected attachment cuts its old beta cycle immediately
            # after itself; the remainder is a linear port with that start.
            rest = cycle[i + 1:] + cycle[:i]
            return_arc = PlanarNode("c" + opposite, ((other,), rest))
            yield onward, PlanarNode("beta" + opposite, ((return_arc, *inner),))


def equivalent_cuts(word: PlanarNode) -> tuple[PlanarNode, ...]:
    """All distinct words reachable by the three Fig. 26 moves and inverses.

    The input is first. A boundary move can select any c on the current
    beta cycle. Moving there exposes its nested opposite-sign C list to the
    next move. These are regular-band cuts of the signed, genus-zero word.
    Every move preserves the number of constructors, hence the closure of
    these finite typed trees is finite.
    """
    if not isinstance(word, PlanarNode) or word.symbol != "b_empty":
        raise ValueError("equivalent cuts require the two-sided b_empty root")
    seen = {word: None}
    pending = deque([word])
    while pending:
        (plus,), (minus,) = pending.popleft().slots
        for sign, opposite, side, other in (("+", "-", plus, minus), ("-", "+", minus, plus)):
            for onward, back in _across(side, other, sign, opposite):
                new_plus, new_minus = (onward, back) if sign == "+" else (back, onward)
                result = PlanarNode("b_empty", ((new_plus,), (new_minus,)))
                if result not in seen:
                    seen[result] = None
                    pending.append(result)
    return tuple(seen)
