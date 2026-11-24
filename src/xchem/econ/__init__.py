"""Techno-economic decision layer.

Turns a cycle-life PREDICTION error into an energy-system DECISION cost. The deployment surface
is early-life cell grading at intake: a storage integrator receiving a batch of cells of an
uncharacterised chemistry grades them accept/reject from the first 100 cycles, before committing
them to packs. A model trained on the chemistries the integrator has seen mis-grades some fraction
of a new chemistry's cells; the asymmetric, costly error is a FALSE ACCEPT -- deploying a cell that
dies early, forcing a premature-replacement / lost-availability event in a fielded pack.

The central quantity is the COST OF CHEMISTRY SHIFT = cross-chemistry grading regret minus
within-chemistry grading regret: the money attributable purely to forcing the model across a
chemistry boundary. Every dollar figure rests on a sensitivity sweep, not a single value.
"""

from xchem.econ.cost import (
    CostParams,
    SCENARIOS,
    cell_costs,
    cost_of_chemistry_shift,
    grade,
    pack_availability_cost_per_mwh,
    summary,
)

__all__ = ["CostParams", "SCENARIOS", "grade", "cell_costs", "summary",
           "cost_of_chemistry_shift", "pack_availability_cost_per_mwh"]
