"""Named alternatives for the materialization components studied in the ablations.

The defaults are RecPo. Each field replaces one function of the materializer.

    salience ......... candidate projection W_ω,h: dominant view v*_ω, or all of V_h
    compatibility .... candidate pool: signatures Σ_ω ⊇ V_h, or every retrieved effect
    path_search ...... segment order: endpoint path operator, or descending support ρ
    covering_order ... unique →_Ω full-cover reorder of the composed chain
    support_threshold  optional gate ρ_h(ω) ≥ threshold
"""
from __future__ import annotations

from dataclasses import dataclass

SALIENCE = ("dominant", "uniform")
COMPATIBILITY = ("signature", "effects")
PATH_SEARCH = ("beam", "local")


@dataclass(frozen=True)
class Components:
    salience: str = "dominant"
    compatibility: str = "signature"
    path_search: str = "beam"
    covering_order: bool = True
    support_threshold: float | None = None

    def __post_init__(self) -> None:
        for name, allowed in (("salience", SALIENCE), ("compatibility", COMPATIBILITY),
                              ("path_search", PATH_SEARCH)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}; got {getattr(self, name)!r}")
