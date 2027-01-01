"""Training cycles of one V.34 start-up, and whether the last one taught us anything.

A V.34 caller that is not understood restarts training (a §11.5 retrain: our own, or one answered during start-up
as an INFO1 retry). Each restart is a cycle. A cycle that fails at the same stage as the one before it, after we sent
the far end the same INFO1c, is the same experiment run again: the line, our measurement and the far end's answer
have not changed, so another cycle has nothing new to try. Ending the attempt then is a measured decision (what we
sent and where it stopped), not a count of retries.

"The same INFO1c" means the same complete measured projection, or, when the preparation deadline cut the measurement
short in both cycles, the same outcome: our own preparation could not finish in time. A truncated projection's
numbers depend only on how far the work got before the deadline, so comparing them would mistake scheduling jitter
for a new measurement (open-loop replay of the Silver Millennium capture on a slower host: four cycles, four
different truncated projections, the same failure every time). A complete projection that differs, even by one rate
step, is new information and the engine's own retry budget (V.34 11.5.1.2, INFO1_RETRY_MAX) keeps governing.

Silver Millennium BBS (2026-12-09, Telnyx and voip.ms): every cycle sent INFO1c [(11,1),(12,1),(0,0),(0,0),(0,0),(0,1)],
the far end kept Tone A on and retrained, four or five times, until it hung up at 70 s. Particles BBS (2026-12-08)
is the counter-case: its first cycle stopped the same way, but the second cycle measured a different projection,
reached data mode, and the third connected at 33600; no two consecutive cycles there were alike.
"""


def _block_key(block) -> tuple:
    if isinstance(block, dict):
        return tuple((k, repr(block[k])) for k in sorted(block))
    return (repr(block),)


class TrainingCycles:
    """Follows a V.34 calling core through its training cycles. ``observe`` is called once per receive block."""

    def __init__(self, info_attr: str = "_info1c_blocks", work_attr: str = "_info1c_work"):
        self.info_attr = info_attr
        self.work_attr = work_attr
        self.cycles = []                 # closed cycles: dicts with 'stage', 'info', 'path'
        self._key = None                 # (core identity, INFO1 retries) of the current cycle
        self._stage = None               # last stage seen in the current cycle
        self._path = []
        self._info_at_start = None       # the core's INFO object when this cycle began (so a stale one is not counted)
        self._core_ref = None            # the core of the current cycle (a wrapper retrain replaces it)
        self._work_at_start = None       # the core's INFO1c preparation job when this cycle began

    def observe(self, core, wrapper_retrains: int = 0) -> bool:
        """Note the core's stage; returns True when a cycle has just closed."""
        if core is None:
            return False
        was = self._key
        if (core is self._core_ref and was is not None and getattr(core, "stage", None) == self._stage
                and wrapper_retrains == was[2] and (getattr(core, "_info1_retries", 0) or 0) == was[1]):
            return False                                     # as at the last block: nearly always
        key = (id(core), int(getattr(core, "_info1_retries", 0) or 0), int(wrapper_retrains or 0))
        stage = getattr(core, "stage", None)
        closed = False
        if self._key is not None and key != self._key:
            info = getattr(self._core_ref, self.info_attr, None)
            work = getattr(self._core_ref, self.work_attr, None)
            if info is None or info is self._info_at_start:
                sent = None                                  # no INFO1c of this cycle's own
            elif work is not None and work is not self._work_at_start and getattr(work, "expired", False):
                sent = ("preparation-deadline",)             # truncated: the numbers say how far the work got
            else:
                sent = tuple(_block_key(b) for b in info)
            self.cycles.append(dict(stage=self._stage, info=sent, path=tuple(self._path)))
            self._path = []
            self._stage = None
            closed = True
        if key != self._key:
            self._key = key
            self._core_ref = core
            self._info_at_start = getattr(core, self.info_attr, None)
            self._work_at_start = getattr(core, self.work_attr, None)
        if isinstance(stage, str) and stage != self._stage:
            self._stage = stage
            self._path.append(stage)
        return closed

    REPEATS = 3

    def repeated(self):
        """The last closed cycle, if it and the two before it were the same experiment: none reached data mode, all
        stopped at the same stage, and all sent the same INFO1c. Otherwise None. Not after two: on a line that loses
        packets the first can end by the loss and the second by the far end's recovery from it (0.15 s of
        INFO1c lost), and both send the same INFO1c because the line itself is the same."""
        last = self.cycles[-self.REPEATS:]
        if len(last) < self.REPEATS or any(c["info"] is None or "data" in c["path"] for c in last):
            return None
        if any(c["stage"] != last[-1]["stage"] or c["info"] != last[-1]["info"] for c in last):
            return None
        return last[-1]
