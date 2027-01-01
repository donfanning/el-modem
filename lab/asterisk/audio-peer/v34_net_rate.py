"""What damaged frames cost at a receive rate, against what the next lower rate would cost (V.42 go-back-N).

A frame with an error in it is sent again, and so is everything after it: until the resent frame arrives, nothing
new does. A loss costs about one round trip of the link, not one frame. At 33600 bit/s and 0.4 s, one loss in six
seconds costs the 7 % that the last 2400 bit/s are worth. Both ends' processing comes on top (0.53 s on a paired line
whose training measured 0.375, 2026-12-24), so this errs towards staying. Timing the losses themselves on the link did
no better there, and on real calls it went wrong: while the far end has nothing to send, the missing frame comes with
whatever it sends next (2.1 and 7.4 s, Level 29).

``NetRate`` counts that time as it goes by, whether anyone sends or not: damaged flags tell of the line too. It keeps
what was lost beyond what the next lower rate would cost, never below zero, and calls for that rate once the excess is
more than a step down and back up again takes. So a bad line is left within seconds, one near the break-even only when
it has cost something, and no rate, line or time is written down here.

Only a lower rate has to help. Clicks and lost packets are as many at the next one: who asks has to know that the line
is noisy enough for the losses (v34_rate_select.noise_damages_frames).
"""


def link_round_trip(core, link):
    """Seconds from a frame to its answer, as the link measured it on frames of ours, else as the training did; None:
    not known."""
    srtt, rate = getattr(link, '_srtt', None), getattr(link, 'rate', None)
    if srtt and rate:
        return srtt / rate
    rtd = getattr(core, 'rtd_samples', None)
    return rtd / 8000 if rtd else None


class NetRate:
    def __init__(self):
        self.rate = None
        self.seconds = self.lost = 0.       # at this rate, and how much of it damaged frames cost
        self.excess = 0.                    # what they cost beyond what the next lower rate would
        self.exchange_seconds = None        # what our last rate exchange took
        self._at = None
        self._until = None                  # until then the last loss, or an interruption, is still being paid for

    def moved(self, rate):
        """A new data epoch: at another rate, or after another training."""
        self.rate = rate
        self.seconds = self.lost = 0.
        self.pause()
        self.forgive()

    @property
    def counting(self):
        return self._at is not None

    def idle(self, now):
        """look() where nothing was lost and nothing is owed: the time counts."""
        if self._at is not None:
            self.seconds += max(0., now - self._at)
            self._at = now

    def pause(self):
        """No data mode: this time counts for nothing."""
        self._at = self._until = None

    def excuse(self, until):
        """Frames damaged before ``until`` say nothing about the rate."""
        self._until = max(until, self._until or until)

    def forgive(self):
        """What was lost so far says nothing about the rate."""
        self.excess = 0.

    def look(self, now, damaged, round_trip, lower):
        """Count the time since the last look, with ``damaged`` frames in it. True: ``lower`` would have been cheaper
        by more than going there takes."""
        if self._at is None:
            self._at = now
            return False
        passed, self._at = max(0., now - self._at), now
        lost = 0.
        if damaged and (self._until is None or now >= self._until):     # frames resent already are no further loss
            lost, self._until = round_trip, now + round_trip
        self.seconds += passed
        self.lost += lost
        self.excess = max(0., self.excess + lost - (1. - lower / self.rate) * passed)
        return self.excess > 2 * (self.exchange_seconds or 3 * round_trip)
