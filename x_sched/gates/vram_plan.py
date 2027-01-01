"""How much GPU memory to ask for, given the most that a run has used."""
import math

SIZES = (22.0, 40.0, 78.0, 130.0)        # the GiB that jobs can have on usual GPUs


def size_for(gib):
    """The smallest of these sizes that has `gib`, or infinity."""
    return next((size for size in SIZES if gib <= size), math.inf)


def size_label(gib):
    size = size_for(gib)
    return f'{int(size)}G' if size < math.inf else f'>{int(SIZES[-1])}G'


def recommend_vram_gib(peak_gib):
    """15% more than the peak, in whole GiB. If this needs a larger GPU and 8% more does not, all that the smaller one has."""
    wanted, size = float(math.ceil(peak_gib * 1.15)), size_for(peak_gib)
    return size if wanted > size >= peak_gib * 1.08 else wanted
