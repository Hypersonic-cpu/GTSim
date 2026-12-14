"""Deterministic logical selections independent of the simulator and backend."""

from dataclasses import dataclass
from hashlib import sha256
import heapq
import json
import math
from pathlib import Path
from random import Random
from typing import Protocol


SELECTION_FIELDS = ["stream", "request", "step", "layer", "query", "ids"]


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def generator(*key):
    return Random(int.from_bytes(sha256(encode(key)).digest(), "big"))


def uniform_ids(
    seed,
    stream,
    request,
    step,
    layer,
    query,
    start,
    stop,
    count,
    *,
    previous=None,
    overlap=None,
):
    """Sample distinct IDs in the half-open logical range [start, stop)."""
    if type(seed) is not int:
        raise ValueError("selection seed must be an integer")
    if start < 0 or count < 1 or stop - start < count:
        raise ValueError("selection count exceeds the eligible range")
    random = generator("uniform/v1", seed, stream, request, step, layer, query)
    if overlap is None or previous is None:
        return sorted(random.sample(range(start, stop), count))

    eligible_previous = {value for value in previous if start <= value < stop}
    if type(overlap) is not int or not 0 <= overlap <= min(
        count, len(eligible_previous)
    ):
        raise ValueError("requested overlap exceeds the eligible previous selection")
    outside = stop - start - len(eligible_previous)
    if count - overlap > outside:
        raise ValueError("not enough new IDs for the requested overlap")
    selected = random.sample(sorted(eligible_previous), overlap)
    selected.extend(
        random.sample(
            [value for value in range(start, stop) if value not in eligible_previous],
            count - overlap,
        )
    )
    return sorted(selected)


def selection_digest(records):
    return sha256(encode({"version": 1, "records": records})).hexdigest()


@dataclass(frozen=True)
class SelectionQuery:
    stream: str
    request: int
    step: int
    layer: int
    query: int
    start: int
    stop: int
    count: int

    @property
    def key(self):
        return self.stream, self.request, self.step, self.layer, self.query


class SelectionProvider(Protocol):
    def select(
        self,
        query: SelectionQuery,
        previous_layer: tuple[int, ...],
        previous_step: tuple[int, ...],
    ) -> tuple[int, ...]: ...


@dataclass(frozen=True)
class SyntheticSelection:
    seed: int
    distribution: str = "uniform"
    exponent: float = 1.0
    hot_fraction: float = 0.2
    hot_probability: float = 0.8
    layer_retention: float = 0.0
    step_retention: float = 0.0
    layer_overlap: int | None = None

    def __post_init__(self):
        if type(self.seed) is not int:
            raise ValueError("selection seed must be an integer")
        if self.distribution not in ("uniform", "zipf", "hot_cold"):
            raise ValueError(f"unknown selection distribution: {self.distribution!r}")
        if type(self.exponent) not in (int, float) or not 0 < self.exponent < math.inf:
            raise ValueError("Zipf exponent must be finite and positive")
        for probability in (self.hot_fraction, self.hot_probability):
            if type(probability) not in (int, float) or not 0 < probability < 1:
                raise ValueError(
                    "hot_fraction and hot_probability must be between zero and one"
                )
        for retention in (self.layer_retention, self.step_retention):
            if type(retention) not in (int, float) or not 0 <= retention <= 1:
                raise ValueError("retention probabilities must be between zero and one")
        if self.layer_overlap is not None and (
            type(self.layer_overlap) is not int
            or self.layer_overlap < 0
            or self.distribution != "uniform"
            or self.layer_retention
            or self.step_retention
        ):
            raise ValueError(
                "exact layer_overlap requires uniform sampling without retention"
            )

    def select(self, site, previous_layer, previous_step):
        if self.layer_overlap is not None and self.layer_overlap > site.count:
            raise ValueError("layer_overlap exceeds selection count")
        if self.distribution == "uniform" and not (
            self.layer_retention or self.step_retention
        ):
            return tuple(
                uniform_ids(
                    self.seed,
                    *site.key,
                    site.start,
                    site.stop,
                    site.count,
                    previous=previous_layer or None,
                    overlap=self.layer_overlap,
                )
            )

        random = generator("synthetic/v1", self.seed, *site.key)
        population = range(site.start, site.stop)
        retained = set()
        for previous, probability in (
            (previous_layer, self.layer_retention),
            (previous_step, self.step_retention),
        ):
            retained.update(
                value
                for value in previous
                if value in population and random.random() < probability
            )
        race = self.race(site, random)
        if len(retained) >= site.count:
            return tuple(
                sorted(heapq.nsmallest(site.count, sorted(retained), key=race))
            )
        remaining = (value for value in population if value not in retained)
        retained.update(
            heapq.nsmallest(site.count - len(retained), remaining, key=race)
        )
        return tuple(sorted(retained))

    def race(self, site, random):
        size = site.stop - site.start
        hot_count = min(size - 1, max(1, math.ceil(size * self.hot_fraction)))

        def rank(value):
            # Logarithm of an exponential race time divided by the item's weight.
            time = math.log(-math.log1p(-max(random.random(), 2**-53)))
            if self.distribution == "zipf":
                log_rank = math.log(value - site.start + 1)
                if self.exponent > 1.0:
                    return time / self.exponent + log_rank
                return time + self.exponent * log_rank
            if self.distribution == "hot_cold" and hot_count:
                if value - site.start < hot_count:
                    return time + math.log(hot_count) - math.log(self.hot_probability)
                return (
                    time
                    + math.log(size - hot_count)
                    - math.log1p(-self.hot_probability)
                )
            return time

        return rank


class TraceSelection:
    def __init__(self, records):
        self.rows = {}
        for stream, request, step, layer, query, ids in records:
            key = stream, request, step, layer, query
            if (
                stream not in ("attention", "router")
                or any(type(n) is not int or n < 0 for n in key[1:])
                or not isinstance(ids, list)
                or any(type(n) is not int for n in ids)
            ):
                raise ValueError(f"invalid trace selection record at {key!r}")
            if key in self.rows:
                raise ValueError(f"duplicate trace selection for {key!r}")
            self.rows[key] = tuple(ids)

    def select(self, query, previous_layer, previous_step):
        try:
            return self.rows[query.key]
        except KeyError:
            raise ValueError(f"missing trace selection for {query.key!r}") from None

    @classmethod
    def from_path(cls, path):
        raw = Path(path).read_bytes()
        document = json.loads(raw)
        if (
            not isinstance(document, dict)
            or (document.get("version"), document.get("fields"))
            != (1, SELECTION_FIELDS)
            or not isinstance(document.get("records"), list)
        ):
            raise ValueError(f"{path}: expected a version 1 selection trace")
        return cls(document["records"]), sha256(raw).hexdigest()


class SelectionHistory:
    def __init__(self, providers: dict[str, SelectionProvider]):
        self.providers = providers
        self.rows = {}
        self.last_layer = {}
        self.records = []

    def select(self, site: SelectionQuery):
        if site.start < 0 or not 1 <= site.count <= site.stop - site.start:
            raise ValueError(
                f"selection count exceeds the eligible range at {site.key!r}"
            )
        if site.key in self.rows:
            raise ValueError(f"duplicate selection at {site.key!r}")
        stream, request, step, layer, query = site.key
        layer_key = stream, request, step, query
        step_key = stream, request, step - 1, layer, query
        ids = self.providers[stream].select(
            site,
            self.last_layer.get(layer_key, ()),
            self.rows.get(step_key, ()),
        )
        if (
            len(ids) != site.count
            or len(set(ids)) != site.count
            or any(value not in range(site.start, site.stop) for value in ids)
        ):
            raise ValueError(
                f"selection is not unique, in range and of the required size at {site.key!r}"
            )
        self.rows[site.key] = ids
        self.last_layer[layer_key] = ids
        self.records.append([*site.key, list(ids)])
        return ids


def selection_provider(spec):
    if not isinstance(spec, dict):
        raise ValueError("selection provider must be a mapping")
    kind = spec.get("provider")
    if kind == "trace":
        if spec.keys() != {"provider", "path"} or not isinstance(spec["path"], str):
            raise ValueError("trace selection provider requires a path")
        return TraceSelection.from_path(spec["path"])
    if kind != "synthetic":
        raise ValueError(f"unknown selection provider: {kind!r}")
    fields = {
        "seed",
        "distribution",
        "exponent",
        "hot_fraction",
        "hot_probability",
        "layer_overlap",
        "layer_retention",
        "step_retention",
    }
    if spec.keys() - (fields | {"provider"}) or "seed" not in spec:
        raise ValueError("invalid synthetic selection provider fields or missing seed")
    distribution = spec.get("distribution", "uniform")
    if "exponent" in spec and distribution != "zipf":
        raise ValueError("exponent requires zipf")
    if (
        spec.keys() & {"hot_fraction", "hot_probability"}
    ) and distribution != "hot_cold":
        raise ValueError("hot_fraction and hot_probability require hot_cold")
    return SyntheticSelection(
        **{key: value for key, value in spec.items() if key != "provider"}
    ), None
