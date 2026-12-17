"""Named depths and widths shared by the runtime and the result checks."""

MTP_TREES = {"graph-tree-recursive-7-segments": ("recursive", 7),
             "graph-tree-recursive-15-segments": ("recursive", 15),
             "graph-tree-parallel-15-segments": ("parallel", 15)}

# The input depth is the number of draft queries. Width counts the submitted
# tree nodes and excludes the anchor in the same way as the serial controls.
EXTENDED_TREES = {
    f"graph-tree-d{depth}-w{width}-segments": ("recursive", width, depth)
    for depth in (7, 11, 15) for width in (15, 31)
}
BEST_TREES = {
    f"graph-tree-best-d{depth}-w{width}{cache}-shared": ("best", width, depth)
    for depth in (7, 11, 15) for width in (15, 31) for cache in ("", "-flex")
    if cache or depth == 11
}
TREE_SHAPES = {**{k: (*value, 7) for k, value in MTP_TREES.items()}, **EXTENDED_TREES, **BEST_TREES}
