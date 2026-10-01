"""Backend-agnostic (numpy / cupy) array helpers."""


def unique_rows(xp, rows):
    """Backend-agnostic equivalent of ``xp.unique(rows, axis=0, return_inverse=True)``.

    ``cupy.unique`` falls back to a Python-level quicksort when ``axis`` is given, and
    every comparison in that sort reads a device scalar back to the host. For the
    few-thousand-row mode index arrays used to group modes that is a few million
    synchronisations and takes tens of seconds, against milliseconds for the numpy
    equivalent. This performs the same operation with one lexsort and a few
    vectorised passes, so it costs the same on either backend.

    args:
        xp: Array module of ``rows`` (``numpy`` or ``cupy``).
        rows: 2D array whose rows are to be deduplicated.

    Returns:
        Tuple of the lexicographically sorted unique rows and, for each input row,
        the index of the matching row in that output.

    """
    rows = xp.asarray(rows)
    if rows.ndim != 2:
        raise ValueError(f"unique_rows expects a 2D array, got shape {rows.shape}.")

    num_rows = rows.shape[0]
    if num_rows == 0:
        return rows.copy(), xp.zeros(0, dtype=xp.int64)

    # lexsort takes its last key as the primary one, so the columns are reversed
    # to sort lexicographically by column 0 first.
    order = xp.lexsort(xp.ascontiguousarray(rows.T[::-1]))
    ordered = rows[order]

    starts_new_row = xp.ones(num_rows, dtype=bool)
    if num_rows > 1:
        starts_new_row[1:] = (ordered[1:] != ordered[:-1]).any(axis=1)

    labels = ordered[starts_new_row]
    inverse = xp.empty(num_rows, dtype=xp.int64)
    inverse[order] = xp.cumsum(starts_new_row) - 1
    return labels, inverse
