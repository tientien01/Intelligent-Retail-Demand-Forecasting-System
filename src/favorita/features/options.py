"""Switches for the R10 feature experiments (all off = the R3 feature set)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

TRAIN_FILTERS = ("leading_zeros", "closures", "dead_series")


@dataclass(frozen=True)
class FeatureOptions:
    """Options of ``build_fold_dataset``; the defaults reproduce R3 exactly.

    - ``train_filters``: training-row filters (subset of ``TRAIN_FILTERS``),
      applied to the training frame only;
    - ``dead_window``: days of all-zero sales up to the cutoff that mark a
      series as dead (``"dead_series"`` filter);
    - ``pay_cycle``: ``days_since_payday`` / ``days_to_payday``;
    - ``rel_promo``: ``rel_promo_28`` / ``rel_promo_56``;
    - ``quake``: ``quake_in_history_56``;
    - ``clean_outliers``: cap the known sales outliers up to ``train_end``;
    - ``encodings``: the R4 G6 columns.
    """

    train_filters: tuple[str, ...] = ()
    dead_window: int = 28
    pay_cycle: bool = False
    rel_promo: bool = False
    quake: bool = False
    clean_outliers: bool = False
    encodings: bool = False

    def validate(self) -> None:
        unknown = [name for name in self.train_filters if name not in TRAIN_FILTERS]
        if unknown:
            raise ValueError(f"unknown train_filters {unknown}; choose from {TRAIN_FILTERS}")
        if int(self.dead_window) < 1:
            raise ValueError(f"dead_window must be >= 1, got {self.dead_window}")

    def to_dict(self) -> dict:
        """JSON-ready dict (``train_filters`` as a list)."""

        out = dataclasses.asdict(self)
        out["train_filters"] = list(self.train_filters)
        return out

    @classmethod
    def from_dict(cls, raw: dict) -> "FeatureOptions":
        known = {field.name for field in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown FeatureOptions keys {sorted(unknown)}")
        values = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
        options = cls(**values)
        options.validate()
        return options
