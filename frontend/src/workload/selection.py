"""Deterministic logical selections independent of the simulator and backend."""

from hashlib import sha256
import json
from random import Random


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def uniform_ids(seed, stream, request, step, layer, query, start, stop, count,
                *, previous=None, overlap=None):
    """Sample distinct IDs in the half-open logical range [start, stop)."""
    if type(seed) is not int:
        raise ValueError("selection seed must be an integer")
    if start < 0 or count < 1 or stop - start < count:
        raise ValueError("selection count exceeds the eligible range")
    key = ["uniform/v1", seed, stream, request, step, layer, query]
    random = Random(int.from_bytes(sha256(encode(key)).digest(), "big"))
    if overlap is None or previous is None:
        return sorted(random.sample(range(start, stop), count))

    eligible_previous = {value for value in previous if start <= value < stop}
    if type(overlap) is not int or not 0 <= overlap <= min(count, len(eligible_previous)):
        raise ValueError("requested overlap exceeds the eligible previous selection")
    outside = stop - start - len(eligible_previous)
    if count - overlap > outside:
        raise ValueError("not enough new IDs for the requested overlap")
    selected = random.sample(sorted(eligible_previous), overlap)
    selected.extend(random.sample(
        [value for value in range(start, stop) if value not in eligible_previous],
        count - overlap,
    ))
    return sorted(selected)


def selection_digest(records):
    return sha256(encode({"version": 1, "records": records})).hexdigest()
