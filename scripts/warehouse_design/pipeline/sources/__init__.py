"""Source adapters: each lists its episodes (``units``) and fetches one as an ``Episode``."""
from __future__ import annotations

SOURCE_NAMES = ("flatnfold", "vrfolding", "agilex", "sim")


def make_source(name: str, **kw):
    if name == "flatnfold":
        from warehouse_design.pipeline.sources.flatnfold import FlatNFoldSource
        return FlatNFoldSource(**kw)
    if name == "vrfolding":
        from warehouse_design.pipeline.sources.vrfolding import VRFoldingSource
        return VRFoldingSource(**kw)
    if name == "agilex":
        from warehouse_design.pipeline.sources.agilex import AgileXSource
        return AgileXSource(**kw)
    if name == "sim":
        from warehouse_design.pipeline.sources.sim import SimSource
        return SimSource(**kw)
    raise ValueError(f"unknown source {name!r}; choose from {SOURCE_NAMES}")
