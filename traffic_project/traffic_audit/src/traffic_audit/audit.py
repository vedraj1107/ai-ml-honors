"""Audit helpers for loop and GPS data. Plain python, no dependencies."""


def _is_null(v):
    return v is None or v != v


def row_count(data):
    # works for a DataFrame, a list of rows, or a dict of column lists
    if isinstance(data, dict):
        return len(next(iter(data.values()))) if data else 0
    return len(data)


def null_count(values):
    return sum(1 for v in values if _is_null(v))


def negative_count(values):
    return sum(1 for v in values if not _is_null(v) and v < 0)


def stuck_zero_runs(values, min_len=30):
    # runs of consecutive zeros at least min_len long, as (start_index, length)
    runs, start = [], None
    for i, v in enumerate(values):
        if not _is_null(v) and v == 0:
            if start is None:
                start = i
        else:
            if start is not None and i - start >= min_len:
                runs.append((start, i - start))
            start = None
    n = len(values)
    if start is not None and n - start >= min_len:
        runs.append((start, n - start))
    return runs


def join_match_rate(left_keys, right_keys):
    # share of left keys that also appear on the right
    left = list(left_keys)
    if not left:
        return 0.0
    right = set(right_keys)
    return sum(1 for k in left if k in right) / len(left)


def audit_counts(values, min_run=30):
    values = list(values)
    runs = stuck_zero_runs(values, min_run)
    return {
        "rows": len(values),
        "nulls": null_count(values),
        "negatives": negative_count(values),
        "stuck_zero_runs": len(runs),
        "stuck_zero_rows": sum(length for _, length in runs),
    }


if __name__ == "__main__":
    demo = [5, 3, -1, None, 0, 0, 0, 0, 2]
    print(audit_counts(demo, min_run=3))
    print(join_match_rate(["a", "b", "c"], ["a", "b"]))