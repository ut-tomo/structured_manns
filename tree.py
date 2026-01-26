def traverse(fn, structure, top_down=False):
    """
    Minimal stand-in for dm-tree's traverse.

    If dm-tree is installed, prefer importing that instead of this stub.

    Applies fn to each leaf of a nested structure composed of dicts, lists, or tuples.
    The `top_down` flag is accepted for API compatibility but not used.
    """
    if isinstance(structure, dict):
        return {k: traverse(fn, v, top_down=top_down) for k, v in structure.items()}
    if isinstance(structure, (list, tuple)):
        mapped = [traverse(fn, v, top_down=top_down) for v in structure]
        return type(structure)(mapped)
    return fn(structure)
