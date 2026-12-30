"""Registry for the station experiment."""

from importlib import import_module

NAMES = ("PatchTST", "TimeMixer", "iTransformer", "DLinear", "TimeXer", "TimesNet")


def create(name, h):
    if name not in NAMES:
        raise ValueError(f"Unknown backbone {name}")
    return import_module(f"models.{name}").Model(h)
