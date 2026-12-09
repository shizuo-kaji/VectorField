"""Single local transitions of rooted planar COT words (UGC, Theorem 4.1).

Patterns use one variable for a subtree and a starred variable for a contiguous
sequence. Only a cyclic port may wrap around its last element. Rule names
are indexed by the H/P identifiers defined in the planar rule tables.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

from .planar_cot import PlanarNode, slot_types
from .planar_cuts import equivalent_cuts
from .planar_repeated_rules import repeated_rules
from .planar_roots import expand_root
from .planar_rules import fixed_rules


@dataclass(frozen=True)
class Transition:
    family: str
    word: PlanarNode
    n: int | None = None


@dataclass(frozen=True)
class _Var:
    name: str
    sequence: bool


@dataclass(frozen=True)
class _Call:
    symbol: str
    args: tuple


_TOKEN = re.compile(r"\*[A-Z][A-Za-z0-9_]*|[A-Za-z][A-Za-z0-9_+\-]*|[][(),]")


def _pattern(source):
    source = "".join(source.split())
    tokens = _TOKEN.findall(source)
    if "".join(tokens) != source:
        raise ValueError(f"invalid rule pattern {source!r}")
    pos = 0

    def group(end):
        nonlocal pos
        items = []
        if tokens[pos] != end:
            items.append(read())
            while tokens[pos] == ",":
                pos += 1
                items.append(read())
        if tokens[pos] != end:
            raise ValueError(f"missing {end!r} in {source}")
        pos += 1
        return tuple(items)

    def read():
        nonlocal pos
        name = tokens[pos]
        pos += 1
        if name == "[":
            return group("]")
        if name.startswith("*") or name[0].isupper():
            return _Var(name.lstrip("*"), name.startswith("*"))
        args = ()
        if pos < len(tokens) and tokens[pos] == "(":
            pos += 1
            args = group(")")
        if not name[0].islower():
            raise ValueError(f"expected a constructor in {source}")
        return _Call(name, args)

    result = read()
    if pos != len(tokens):
        raise ValueError(f"unexpected suffix in {source}")
    return result


@dataclass(frozen=True)
class _Rule:
    family: str
    source: object
    target: object
    n: int | None


@lru_cache(maxsize=64)
def _rules(n=None):
    rows = fixed_rules() if n is None else repeated_rules(n)
    rules = []
    for family, left, right in rows:
        lhs, rhs = _pattern(left), _pattern(right)
        if isinstance(lhs, tuple) or isinstance(rhs, tuple):
            lhs = lhs if isinstance(lhs, tuple) else (lhs,)
            rhs = rhs if isinstance(rhs, tuple) else (rhs,)
        rules.append(_Rule(family, lhs, rhs, n))
    return tuple(rules)


def _rotations(seq):
    yield seq
    for start in range(1, len(seq)):
        yield seq[start:] + seq[:start]


def _bind(var, value, env):
    if var.name not in env:
        yield {**env, var.name: value}
    elif env[var.name] == value:
        yield env


def _match_list(pattern, items, env):
    """Enumerate all splittings; two adjacent list variables can split anywhere."""
    if not pattern:
        if not items:
            yield env
        return
    first, rest = pattern[0], pattern[1:]
    if isinstance(first, _Var) and first.sequence:
        if not rest:
            yield from _bind(first, items, env)
            return
        # Leave a slot for each remaining single item. When the suffix has
        # fixed length there is exactly one possible split.
        mandatory = sum(not (isinstance(item, _Var) and item.sequence) for item in rest)
        last = len(items) - mandatory
        if last < 0:
            return
        stops = (last,) if mandatory == len(rest) else range(last + 1)
        for stop in stops:
            for bound in _bind(first, items[:stop], env):
                yield from _match_list(rest, items[stop:], bound)
    elif items:
        for bound in _match(first, items[0], env):
            yield from _match_list(rest, items[1:], bound)


def _ports(call):
    """Associate the notation in the rule tables with the typed COT ports."""
    signature = slot_types(call.symbol)
    if len(signature) == 1 and signature[0][1] == "pair":
        yield "pair", call.args
        return
    if len(signature) != len(call.args):
        raise ValueError(f"wrong number of ports in rule for {call.symbol}")
    for (_, order), argument in zip(signature, call.args):
        yield order, argument


def _match_ports(ports, slots, env):
    if not ports:
        yield env
        return
    (order, pat), items = ports[0], slots[0]
    if order == "one":
        alternatives = _match(pat, items[0], env)
    else:
        rotations = _rotations(items) if order in ("cyclic", "pair") else (items,)
        alternatives = (bound for rotation in rotations for bound in _match_list(pat, rotation, env))
    for bound in alternatives:
        yield from _match_ports(ports[1:], slots[1:], bound)


def _match(pat, node, env):
    if isinstance(pat, _Var):
        if pat.sequence:
            raise ValueError("a sequence variable needs a list port")
        yield from _bind(pat, node, env)
    elif isinstance(pat, _Call) and pat.symbol == node.symbol:
        yield from _match_ports(tuple(_ports(pat)), node.slots, env)


def _build_list(pat, env):
    result = []
    for item in pat:
        if isinstance(item, _Var) and item.sequence:
            result.extend(env[item.name])
        else:
            result.append(_build(item, env))
    return tuple(result)


def _build(pat, env):
    if isinstance(pat, _Var):
        return env[pat.name]
    slots = tuple((_build(arg, env),) if order == "one" else _build_list(arg, env)
                  for order, arg in _ports(pat))
    return PlanarNode(pat.symbol, slots)


def _list_edits(items, cyclic, source, target):
    # Rule table top-level sequences are local strings of atoms, with their
    # prefix/suffix supplied by the enclosing port, never unbound list holes.
    width = len(source)
    if width > len(items):
        return
    for start in range(len(items) if cyclic else len(items) - width + 1):
        stop = start + width
        if cyclic:
            rotated = items[start:] + items[:start]
            before, window, after = (), rotated[:width], rotated[width:]
        else:
            before, window, after = items[:start], items[start:stop], items[stop:]
        for env in _match_list(source, window, {}):
            yield before + _build_list(target, env) + after


def _rewrites(node, source, target):
    if isinstance(source, _Call):
        for env in _match(source, node, {}):
            yield _build(target, env)
    for i, ((_, order), slot) in enumerate(zip(slot_types(node.symbol), node.slots)):
        def replace(new_slot, i=i):
            return PlanarNode(node.symbol, node.slots[:i] + (new_slot,) + node.slots[i+1:])

        if isinstance(source, tuple) and order in ("linear", "cyclic"):
            for edited in _list_edits(slot, order == "cyclic", source, target):
                yield replace(edited)
        for j, child in enumerate(slot):
            for changed in _rewrites(child, source, target):
                yield replace(slot[:j] + (changed,) + slot[j+1:])


def _index_bound(word):
    count = 0
    longest_port = 0
    pending = [word]
    while pending:
        node = pending.pop()
        count += node.symbol in ("c+", "c-")
        for (kind, _), slot in zip(slot_types(node.symbol), node.slots):
            if kind in ("C+", "C-"):
                longest_port = max(longest_port, len(slot))
        pending.extend(child for slot in node.slots for child in slot)
    # Each indexed pattern also selects at least n c's in a single port.
    return min((count + 1) // 2, longest_port)


_REPEATED = frozenset(("H16", "H17", "H32", "H33"))


def _applicable_rules(word, family) -> Iterator[_Rule]:
    for rule in _rules():
        if family is None or rule.family == family:
            yield rule
    if family is None or family in _REPEATED:
        # The shortest repeated side contains 2n-1 explicitly selected c's.
        # (Other c's may be hidden inside an inserted subtree or a list.)
        for n in range(1, _index_bound(word) + 1):
            for rule in _rules(n):
                if family is None or rule.family == family:
                    yield rule


def transitions(
    word: PlanarNode, family: str | None = None, *, reverse: bool = False
) -> tuple[Transition, ...]:
    """Distinct outcomes of a single forward (or reverse) rule, including self-edges.

    H/P numbers refer to schematic families. When a substitution involves
    the outer boundary itself, the result uses its two-sided cut (Fig. 8).
    """
    if not isinstance(word, PlanarNode) or word.kind != "root":
        raise ValueError("a rooted planar COT word is required")
    if family is not None and family not in _REPEATED and all(r.family != family for r in _rules()):
        raise ValueError(f"unknown planar transition family {family!r}")
    results = {}
    cut = expand_root(word) if word.symbol.startswith("beta_empty") else None
    for rule in _applicable_rules(word, family):
        source, target = (rule.target, rule.source) if reverse else (rule.source, rule.target)
        for updated in _rewrites(word, source, target):
            results[Transition(rule.family, updated, rule.n)] = None
        # A beta_empty root abbreviates a cut with an explicit physical
        # boundary on one side. Its C-list and interior were handled above.
        # A rewrite of beta itself can move that boundary below a saddle or
        # exchange it with another boundary. Keep the cut for such results.
        if cut is not None and isinstance(source, _Call):
            index = 0 if word.symbol.endswith("+") else 1
            for env in _match(source, cut.slots[index][0], {}):
                slots = list(cut.slots)
                slots[index] = (_build(target, env),)
                results[Transition(rule.family, PlanarNode("b_empty", tuple(slots)), rule.n)] = None
    return tuple(results)


def transitions_at_all_cuts(
    word: PlanarNode, family: str | None = None, *, reverse: bool = False
) -> tuple[Transition, ...]:
    """One step modulo regular-band root transpositions on a two-sided word.

    Take every input cut so that an initial cut through an event cannot hide
    it. Report one representative per family, index and output cut class.
    """
    representatives = {}
    results = set()
    for cut in equivalent_cuts(word):
        for step in transitions(cut, family, reverse=reverse):
            if step.word not in representatives:
                outputs = equivalent_cuts(step.word)
                least = min(outputs, key=PlanarNode.word)
                representatives.update(dict.fromkeys(outputs, least))
            results.add(Transition(step.family, representatives[step.word], step.n))
    return tuple(sorted(results, key=lambda t: (t.family, t.n or 0, t.word.word())))
