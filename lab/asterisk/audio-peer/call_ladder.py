"""One live-correction ladder per call (plans/dynamic-adaptation-plan.md, step 4).

Cheapest first; each rung has a measured trigger and a per-call limit:

1. ride_out     concealment, erasure, data-fault holds        (the receive path; recorded here when they act)
2. retransmit   LAPM REJ / T401                               (V42Layer; its N400 is the spec's limit)
3. renegotiate  a connected rate exchange, ours or the peer's (v34_auto_rate / v34_online_control)
4. retrain      tone A/B and phase 2 again, carrying LAPM     (the modems; admitted here, against one budget)
5. clear_down   exhausted limits, the peer's DISC or hang-up  (the modem's _fail; recorded here)

The mechanisms stay where they are. What lives here is the decision whether a rung may act, the limit it
acts against, and one history of what every rung did, so a call's report shows the ladder as one sequence.
"""
from __future__ import annotations

from collections import deque

from v34_retrain_budget import RetrainBudget

RUNGS = ("ride_out", "retransmit", "renegotiate", "retrain", "clear_down")


class CallLadder:
    def __init__(self, retrain_limit: int = 2, history: int = 64, budget: RetrainBudget | None = None):
        self.budget = budget if budget is not None else RetrainBudget(retrain_limit)
        self.history = deque(maxlen=history)
        self.counts = {r: 0 for r in RUNGS}
        self.stepdowns = 0                    # retrains beyond the budget that lowered the rate

    @property
    def retrain_limit(self) -> int:
        return self.budget.limit

    @property
    def retrain_left(self) -> bool:
        """Whether the budget still admits a retrain: what a step up needs, since one that fails costs a retrain."""
        return self.budget.used < self.budget.limit

    def record(self, rung: str, what: str, t: float | None = None, **fields) -> None:
        if rung not in RUNGS:
            raise ValueError(f"unknown ladder rung {rung!r}")
        self.counts[rung] += 1
        self.history.append(dict(rung=rung, what=what, t=None if t is None else round(t, 3), **fields))

    # -- rung 4 ---------------------------------------------------------------------------------------------------
    def lapm_retries(self, count: int, **evidence) -> None:
        for _ in range(count):
            self.record('retransmit', 'LAPM T401 expired', **evidence)

    def establishment_recovery(self, reason: str, **evidence) -> None:
        # The protocol delegates recovery to physical renegotiation. This is
        # a request, not a claim that a rate exchange has already completed.
        self.record('renegotiate', reason, action='request full retrain', **evidence)

    def admit_retrain(self, kind: str, *, t: float | None = None, lowers_rate: bool = False,
                      max_stepdowns: int = 0, peer_after_stable: bool = False) -> str | None:
        """Whether a retrain of ``kind`` may start, and on what: 'budget' (one of the per-call budget), 'stepdown'
        (beyond the budget, because it lowers the rate and so makes progress -- at most ``max_stepdowns`` such),
        'stable' (a peer's retrain after data mode held for the budget's stable period). None: refused, and the
        caller clears the call down. Takes from the budget when it admits on it."""
        how = None
        if self.budget.used < self.budget.limit:
            self.budget.take()
            how = "budget"
        elif lowers_rate and self.stepdowns < max_stepdowns:
            self.stepdowns += 1
            how = "stepdown"
        elif peer_after_stable:
            how = "stable"
        self.record("retrain", kind, t, admitted=how, used=self.budget.used, limit=self.budget.limit)
        return how

    # -- rung 5 ---------------------------------------------------------------------------------------------------
    def clear_down(self, why: str, t: float | None = None) -> None:
        self.record("clear_down", why, t)

    def report(self) -> dict:
        return dict(rungs=list(RUNGS), counts=dict(self.counts), retrain_budget=self.budget.report(),
                    stepdowns=self.stepdowns, history=list(self.history))


def ladder_of(modem) -> CallLadder:
    """The modem's ladder, made on first use around whatever retrain budget it already holds."""
    ladder = modem.__dict__.get("_call_ladder")
    if ladder is None:
        budget = modem.__dict__.get("_retrain_budget")
        ladder = CallLadder(getattr(modem, "RETRAIN_MAX", 2), budget=budget)
        modem.__dict__["_call_ladder"] = ladder
        modem.__dict__["_retrain_budget"] = ladder.budget
    return ladder
