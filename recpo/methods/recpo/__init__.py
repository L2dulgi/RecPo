"""RecPo, organized by the paper's two stages, knowledge base and materialization.

    recpo
    ├── specification ........ φ_Ω: procedure records, sequences, views
    ├── procedure_kb ......... K_Ω: G_v, c_v, λ_ω(v), E, Σ_ω, μ, unidirectional views, →_Ω
    ├── materialization ...... φ: query abstraction, segment binding, path operator,
    │                          composition
    └── policy ............... open-loop or segment-gated execution of the chain
"""
from .policy import RecPo

__all__ = ["RecPo"]
