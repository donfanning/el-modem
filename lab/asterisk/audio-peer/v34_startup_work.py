"""Cooperative startup work: all execution stays on the receiver callback."""
import time


class _Cost:
    """EWMA and mean absolute deviation, in seconds (not statistical variance)."""
    mean = None
    deviation = 0.

    def observe(self, value):
        if self.mean is None:
            self.mean, self.deviation = value, value/2
        else:
            self.deviation += (abs(value-self.mean)-self.deviation)/4
            self.mean += (value-self.mean)/8


class CallbackBudget:
    """Earliest feasible preparation within measured media-service headroom."""
    def __init__(self):
        self.service, self.prediction, self.atomic, self.tx_service = _Cost(), _Cost(), _Cost(), _Cost()
        self.packet_seconds = None
        self.overrun = 0.                   # time our own callbacks have run past their packets, not yet made up
        self.total_predictions = self.completed_predictions = 0
        self.active_prediction = False
        self.active_seconds = 0.
        self.last = {}

    def progress(self, event, elapsed):
        self.atomic.observe(elapsed)
        if self.active_prediction:
            self.active_seconds += elapsed
        if 'prediction_count' in event:
            self.total_predictions = event['prediction_count']
        if event.get('prediction_started'):
            self.active_prediction, self.active_seconds = True, 0.
        if event.get('prediction_finished'):
            self.prediction.observe(self.active_seconds)
            self.completed_predictions += 1
            self.active_prediction = False

    def callback(self, busy_seconds, packet_seconds, idle_seconds=0.):
        """One callback for a packet of this length. Idle time before it means that no packet was waiting."""
        self.overrun = max(0.,max(0.,self.overrun-idle_seconds)+busy_seconds-packet_seconds)

    def allowance(self, time_left, atomic_seconds, current_service):
        packet = self.packet_seconds
        if packet is None:
            self.last = dict(mode='awaiting-packet-interval', allowance_seconds=0.)
            return 0.
        service = max(current_service,self.service.mean or 0.)
        # TX is serviced on another thread. Normalize its observed cost by
        # media duration so different TX/RX chunk sizes share one time basis.
        tx_service = (self.tx_service.mean or 0.)*packet
        tx_deviation = self.tx_service.deviation*packet
        # Use a recent estimate for control. An all-time cold peak cannot
        # decay and would permanently starve the work it is meant to protect.
        atomic_reserve = (atomic_seconds if self.atomic.mean is None
                          else self.atomic.mean+4*self.atomic.deviation)
        reserve = 4*(self.service.deviation+tx_deviation)+atomic_reserve
        capacity = max(0.,packet-service-tx_service-self.overrun-4*(self.service.deviation+tx_deviation))
        headroom = max(0.,capacity-atomic_reserve)
        remaining = None
        callbacks = max(1,int(max(0.,time_left)/packet)-1)
        if self.prediction.mean is not None:
            upper = self.prediction.mean+4*self.prediction.deviation
            remaining = max(0.,upper*(self.total_predictions-self.completed_predictions)
                            -(self.active_seconds if self.active_prediction else 0.))+atomic_reserve
        # Before observing the first atomic operation, execute one bounded
        # generator step to acquire a cost; no millisecond bootstrap value.
        # The peer's independently running timer is unknown. Its response
        # must not be delayed merely because our local guard has slack.
        # A stall can raise the atomic reserve above the whole capacity. No
        # reserve makes a step that long fit, and one step a packet until the
        # estimate has decayed cost up to 0.4 s (2026-12-22), so go on in half
        # the capacity. A further stall there is made up first (overrun).
        probing = headroom <= 0 < capacity
        allowance = 0. if not atomic_seconds else capacity/2 if probing else headroom
        self.last = dict(mode='variance-probe' if probing else 'measured-headroom',
                         packet_seconds=packet, service_seconds=service,
                         tx_service_seconds=tx_service,tx_deviation_seconds=tx_deviation,
                         service_deviation_seconds=self.service.deviation,
                         atomic_reserve_seconds=atomic_reserve,
                         reserve_seconds=reserve, headroom_seconds=headroom,
                         service_capacity_seconds=capacity, overrun_seconds=self.overrun,
                         remaining_work_seconds=remaining, callbacks_left=callbacks,
                         required_allowance_seconds=None if remaining is None else remaining/callbacks,
                         allowance_seconds=allowance,
                         forecast_exceeds_capacity=remaining is not None and remaining>headroom*callbacks)
        return allowance


class SpareTime:
    """A generator's steps, in the time that callbacks leave before the next packet."""
    def __init__(self, steps):
        self.steps, self.budget = steps, CallbackBudget()
        self.done, self.result = False, None

    def step(self):
        try:
            next(self.steps)
        except StopIteration as end:
            self.done, self.result = True, end.value

    def after(self, packet_seconds, service_seconds):
        """After a callback that took ``service_seconds`` for a packet of ``packet_seconds``: at least one step."""
        budget = self.budget
        budget.packet_seconds = packet_seconds
        budget.service.observe(service_seconds)
        started = time.perf_counter()
        slowest = 0.
        while not self.done:
            before = time.perf_counter()
            self.step()
            took = time.perf_counter()-before
            slowest = max(slowest, took)
            budget.progress({}, took)
            if time.perf_counter()-started >= budget.allowance(packet_seconds, slowest, service_seconds):
                break
        budget.callback(service_seconds+time.perf_counter()-started, packet_seconds)

    def finish(self):
        """What is left, now: the result is needed."""
        while not self.done:
            self.step()
        return self.result


class StartupWork:
    def __init__(self, steps, deadline_sample, start_sample, sample_rate=8000,
                 budget_seconds=.003, clock=time.perf_counter, dynamic=False):
        self.steps = iter(steps)
        self.deadline_sample = deadline_sample
        self.sample_rate = sample_rate
        self.clock = clock
        self.wall_deadline = clock() + max(0, deadline_sample-start_sample)/sample_rate
        self.budget = budget_seconds
        self.checkpoint = None
        self.checkpoint_step = None                 # the step whose blocks the checkpoint is
        self.result = None
        self.done = self.expired = False
        self.slices = self.steps_completed = 0
        self.max_slice_seconds = self.max_step_seconds = 0.
        self.total_seconds = 0.
        self.step_seconds = {}
        self.max_step_name = None
        self.max_step_cpu_seconds = self.max_slice_cpu_seconds = 0.
        self.deferred_slices = 0
        self.callbacks = []
        self.callback_count = self.callback_rows_dropped = 0
        self.last_callback_end = None
        self.max_callback_seconds = 0.
        self.reported = False
        self.feedback = CallbackBudget() if dynamic else None
        self.tx_callback_count = 0
        self.max_tx_callback_seconds = 0.

    def advance(self, sample, *, stop_at=None, packet_samples=None, callback_started=None):
        if self.done:
            return
        started = self.clock()
        service = 0. if callback_started is None else max(0.,started-callback_started)
        if self.feedback is not None and packet_samples:
            self.feedback.packet_seconds = packet_samples/self.sample_rate
        if self.feedback is not None:
            left = min((self.deadline_sample-sample)/self.sample_rate,self.wall_deadline-started)
            self.budget = self.feedback.allowance(left,self.max_step_seconds,service)
        cpu_started = time.thread_time()
        self.slices += 1
        try:
            while True:
                if sample >= self.deadline_sample or self.clock() >= self.wall_deadline:
                    self.expired = self.done = True
                    self.result = self.checkpoint
                    self.steps.close()
                    return
                # The caller can reserve a portion of this callback for RX
                # service. A spent callback budget defers work, never turns
                # it into a protocol timeout or consumes the next step.
                if stop_at is not None and self.clock() >= stop_at:
                    self.deferred_slices += 1
                    return
                if (self.feedback is not None and self.feedback.packet_seconds is not None
                        and self.feedback.last.get('service_capacity_seconds',0.) <= 0):
                    self.deferred_slices += 1
                    return
                before = self.clock()
                cpu_before = time.thread_time()
                try:
                    progress = next(self.steps)
                except StopIteration as completed:
                    self.result, self.done = completed.value, True
                    return
                elapsed = self.clock()-before
                if self.feedback is not None:
                    self.feedback.progress(progress or {},elapsed)
                self.max_step_cpu_seconds = max(self.max_step_cpu_seconds,time.thread_time()-cpu_before)
                if elapsed > self.max_step_seconds:
                    self.max_step_seconds = elapsed
                    self.max_step_name = (progress or {}).get("step","unlabelled")
                self.steps_completed += 1
                label = (progress or {}).get("step", "unlabelled")
                self.step_seconds[label] = self.step_seconds.get(label, 0.) + elapsed
                if progress and 'blocks' in progress:
                    self.checkpoint, self.checkpoint_step = progress['blocks'], label
                if self.feedback is not None and self.budget:
                    left = min((self.deadline_sample-sample)/self.sample_rate,self.wall_deadline-self.clock())
                    self.budget = self.feedback.allowance(left,self.max_step_seconds,service)
                if self.clock()-started >= self.budget:
                    return
        finally:
            elapsed = self.clock()-started
            self.max_slice_cpu_seconds = max(self.max_slice_cpu_seconds,time.thread_time()-cpu_started)
            self.total_seconds += elapsed
            self.max_slice_seconds = max(self.max_slice_seconds, elapsed)

    def record_callback(self, preparation_seconds, callback_seconds, samples, scope):
        if self.feedback is not None and samples:       # without samples: a part of a callback, no measure of one
            self.feedback.service.observe(max(0.,callback_seconds-preparation_seconds))
            self.charge(callback_seconds,samples)
        self.callback_count += 1
        self.max_callback_seconds = max(self.max_callback_seconds,callback_seconds)
        if len(self.callbacks) == 256:
            self.callbacks.pop(0)
            self.callback_rows_dropped += 1
        self.callbacks.append(dict(preparation_seconds=preparation_seconds,
                                   callback_seconds=callback_seconds,
                                   packet_seconds=samples/self.sample_rate, scope=scope,
                                   allowance_seconds=self.budget,
                                   # Keep every callback duration, but do not
                                   # deep-copy the full controller state once
                                   # per row in the final real-time event.
                                   feedback=None if self.feedback is None else {
                                       key:self.feedback.last.get(key) for key in
                                       ('mode','headroom_seconds','remaining_work_seconds')}))

    def charge(self, callback_seconds, samples):
        """Note what a callback that has just ended took, for the following ones to make up."""
        if self.feedback is not None:
            end = self.clock()
            idle = 0. if self.last_callback_end is None else max(0.,end-callback_seconds-self.last_callback_end)
            self.feedback.callback(callback_seconds,samples/self.sample_rate,idle)
            self.last_callback_end = end

    def record_tx(self, seconds, samples):
        if samples:
            self.tx_callback_count += 1
            self.max_tx_callback_seconds = max(self.max_tx_callback_seconds,seconds)
            if self.feedback is not None:
                self.feedback.tx_service.observe(seconds/(samples/self.sample_rate))

    def report(self, sample=None):
        return dict(slices=self.slices, steps=self.steps_completed,
                    total_seconds=self.total_seconds, max_slice_seconds=self.max_slice_seconds,
                    max_step_seconds=self.max_step_seconds, max_slice_cpu_seconds=self.max_slice_cpu_seconds,
                    max_step_cpu_seconds=self.max_step_cpu_seconds, expired=self.expired,
                    step_seconds=dict(self.step_seconds), max_step_name=self.max_step_name,
                    deadline_sample=self.deadline_sample, has_completed_result=self.result is not None,
                    budget_seconds=self.budget, deferred_slices=self.deferred_slices,
                    feedback=None if self.feedback is None else dict(self.feedback.last,
                        prediction_mean_seconds=self.feedback.prediction.mean,
                        prediction_deviation_seconds=self.feedback.prediction.deviation,
                        total_predictions=self.feedback.total_predictions,
                        completed_predictions=self.feedback.completed_predictions),
                    callback_count=self.callback_count, callbacks=list(self.callbacks),
                    callback_rows_dropped=self.callback_rows_dropped,
                    max_callback_seconds=self.max_callback_seconds,
                    tx_callback_count=self.tx_callback_count,max_tx_callback_seconds=self.max_tx_callback_seconds,
                    wall_slack_seconds=self.wall_deadline-self.clock(),
                    sample_slack_seconds=None if sample is None else (self.deadline_sample-sample)/self.sample_rate)
