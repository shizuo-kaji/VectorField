"""Finite-domain implications used by the disk interleaving decision problem."""


def solve_implications(
    domains: list[int], rules: set[tuple[int, int, int, int]],
) -> tuple[int, ...] | None:
    """Choose one set bit per domain so every (x=a) => (y=b) holds.

    Values in rules and in the returned witness are bit indices. A value may
    appear in a rule even when it is outside that variable's current domain.
    """
    if any(type(mask) is not int or mask < 0 for mask in domains):
        raise ValueError("domains must be nonnegative integer masks")
    if any(mask == 0 for mask in domains):
        return None

    masks = list(domains)
    forward = [{} for _ in masks]
    reverse = [{} for _ in masks]
    for x, a, y, b in rules:
        if (any(type(i) is not int or i < 0 for i in (x, a, y, b))
                or x >= len(masks) or y >= len(masks)):
            raise ValueError("implications need valid variables and nonnegative value indices")
        if a >= domains[x].bit_length() or not (domains[x] & (1 << a)):
            continue
        a_bit = 1 << a
        if x == y:
            if a != b:
                masks[x] &= ~a_bit
            continue
        if b >= domains[y].bit_length() or not (domains[y] & (1 << b)):
            masks[x] &= ~a_bit
            continue
        b_bit = 1 << b
        forward[x].setdefault(a_bit, []).append((y, b_bit))
        reverse[y].setdefault(b_bit, []).append((x, a_bit))

    if any(mask == 0 for mask in masks):
        return None
    trail = []

    def narrow(var, allowed, pending):
        old = masks[var]
        new = old & allowed
        if not new:
            return False
        if old != new:
            trail.append((var, old))
            masks[var] = new
            pending.append((var, old ^ new, new if new.bit_count() == 1 else 0))
        return True

    def propagate(pending):
        while pending:
            var, removed, assigned = pending.pop()
            if assigned:
                for target, required in forward[var].get(assigned, ()):
                    if not narrow(target, required, pending):
                        return False
            while removed:
                bit = removed & -removed
                removed ^= bit
                for source, forbidden in reverse[var].get(bit, ()):
                    if not narrow(source, ~forbidden, pending):
                        return False
        return True

    # Seed implications both from singletons and from values ruled out above.
    initial = [(i, domains[i] ^ m, m if m.bit_count() == 1 else 0)
               for i, m in enumerate(masks) if m != domains[i] or m.bit_count() == 1]
    if not propagate(initial):
        return None
    trail.clear()

    # Free variables can take any remaining bit. For the others, branch first
    # on small domains; use an explicit decision stack and undo changes in place.
    constrained = [i for i in range(len(masks)) if forward[i] or reverse[i]]
    stack = []
    while True:
        var = min((i for i in constrained if masks[i].bit_count() > 1),
                  key=lambda i: masks[i].bit_count(), default=None)
        if var is None:
            return tuple((m & -m).bit_length() - 1 for m in masks)
        stack.append((var, masks[var], len(trail)))
        while stack:
            var, remaining, checkpoint = stack.pop()
            while len(trail) > checkpoint:
                changed, old = trail.pop()
                masks[changed] = old
            choice = remaining & -remaining
            if remaining != choice:
                stack.append((var, remaining ^ choice, checkpoint))
            pending = []
            if narrow(var, choice, pending) and propagate(pending):
                break
        else:
            return None
