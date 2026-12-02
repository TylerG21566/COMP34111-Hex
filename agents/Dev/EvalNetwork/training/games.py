import numpy as np
from encode import CELLS

RECORD = np.dtype([("cells", "u1", CELLS), ("to_move", "u1"), ("result", "i1"),
                   ("full", "u1"), ("policy", "<f4", CELLS)])
assert RECORD.itemsize == 608


def read_positions(path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    raw = raw[: len(raw) // RECORD.itemsize * RECORD.itemsize]   # drop a half-written game
    return raw.view(RECORD)


def check(positions: np.ndarray) -> None:
    """Quick checks that catch most bugs in the data, before any training."""
    assert np.allclose(positions["policy"].sum(axis=1), 1.0, atol=1e-4)
    assert set(np.unique(positions["result"])) <= {-1, 1}
    starts = np.flatnonzero((positions["cells"] != 0).sum(axis=1) == 0)  # empty board = new game
    for begin, end in zip(starts, list(starts[1:]) + [len(positions)]):
        r = positions["result"][begin:end]
        assert (r[:-1] == -r[1:]).all(), "results must alternate within a game"
        assert r[-1] == 1, "the last position's mover won"
    # the side to move never has a stone on the cells its policy targets
    occupied = positions["cells"] != 0
    assert (positions["policy"][occupied] == 0).all()
    print(f"{len(starts)} games, {len(positions)} positions: ok")