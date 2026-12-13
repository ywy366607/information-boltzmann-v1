"""Minimal executable semantic kernel for the Lifecore unified reduction.

All five core abstractions (`DiscreteGenKernel`, `AffineMacroKernel`,
`CausalTicketJournal`, `RefutationDomain`, `StockEconomy`) instantiate the single
marked partial generative relation G_a(x; de, dy) and its irreducible boundary
contracts without importing any legacy solver as a runtime dependency.
"""

from .kernel import (
    AffineMacroKernel,
    CausalTicketJournal,
    CompiledContinuation,
    DiscreteGenKernel,
    Phase,
    Producer,
    RefutationDomain,
    Stock,
    StockEconomy,
)

__all__ = [
    "AffineMacroKernel",
    "CausalTicketJournal",
    "CompiledContinuation",
    "DiscreteGenKernel",
    "Phase",
    "Producer",
    "RefutationDomain",
    "Stock",
    "StockEconomy",
]
