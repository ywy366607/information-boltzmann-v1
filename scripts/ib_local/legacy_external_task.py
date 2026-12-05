"""Stackful continuation exclusively for the pre-v21 synchronous protocol."""
from contextvars import copy_context
import time
import torch
from scripts.ib_local.persistent_rhythm import _tick, _poll_inside, diagnostics


class ExternalTask:
    """Same-thread continuation of the ORIGINAL complete external step.

    The runnable Python stack is transient. Checkpoints commit at completed
    external transactions; persisted plans, clocks, pending credit and RNG
    retain the ordinary complete-body restore contract.
    """
    def __init__(self, engine, execute):
        from greenlet import greenlet, getcurrent
        self.engine, self.parent = engine, getcurrent()
        self.phase, self.allow_poll = None, False
        self.offered = False
        self.advances = 0
        self.started = time.perf_counter()
        self.owner_grad = torch.is_grad_enabled()
        self.worker = greenlet(lambda: self._run(execute), parent=self.parent)
        self.worker.gr_context = copy_context()

    def yield_at(self, phase, *, allow_poll=False, **data):
        self.phase, self.allow_poll, self.offered = phase, allow_poll, False
        receipt = _tick(self.engine, phase, **data)
        grad = torch.is_grad_enabled()
        torch.set_grad_enabled(self.owner_grad)
        try:
            self.parent.switch(receipt)
        finally:
            torch.set_grad_enabled(grad)

    def _run(self, execute):
        engine = self.engine
        advance, take = engine._advance, engine.world.take
        missing = object()
        own_advance = vars(engine).get('_advance', missing)
        own_take = vars(engine.world).get('take', missing)
        def observed_take(*args, **kwargs):
            result = take(*args, **kwargs)
            self.yield_at('world_arrived', received_bytes=len(result[0])+len(result[1]),
                          new_world_evidence=True)
            return result
        def completed_advance(*args, **kwargs):
            result = advance(*args, **kwargs)
            # All backward/optimizer/recurrent/P capture work has returned.
            # The next objective has not started. Quiet affects its true input.
            self.advances += 1
            self.yield_at('response_updated' if self.advances == 1 else 'continuation_updated',
                          allow_poll=True, new_world_evidence=False)
            return result
        engine.world.take, engine._advance = observed_take, completed_advance
        try:
            return execute(engine)
        finally:
            for owner, name, original in ((engine, '_advance', own_advance),
                                          (engine.world, 'take', own_take)):
                if original is missing:
                    delattr(owner, name)
                else:
                    setattr(owner, name, original)

    def resume(self):
        e = self.engine
        if self.allow_poll and not self.offered and not e.autonomous_ready:
            self.offered = True
            from scripts.ib_local import phase_coupled_rhythm
            if phase_coupled_rhythm.allow_mid_poll(e):
                receipt = _poll_inside(e)
                event = _tick(e, 'coupled_'+receipt['kind'], after=self.phase,
                              new_world_evidence=False)
                e.autonomous_event_clock += 1
                return dict(autonomous_event=dict(receipt, event=e.autonomous_event_clock,
                    within_external=True), rhythm_event=event, updates=0,
                    external_bytes=0, self_bytes=0, internal_ticks=e.joint_internal_ticks)
        try:
            result = self.worker.switch()
        except BaseException:
            e._rhythm_runtime = None
            raise
        if self.worker.dead:
            e._rhythm_runtime = None
            e.rhythm_state['external'] += 1
            _tick(e, 'settled', new_world_evidence=False)
            result['persistent_rhythm'] = diagnostics(e)
            result['persistent_rhythm']['transaction_seconds'] = time.perf_counter()-self.started
            return result
        e.autonomous_event_clock += 1
        return dict(autonomous_event=dict(kind='handoff', event=e.autonomous_event_clock,
            phase=self.phase, new_world_evidence=result['new_world_evidence']),
            rhythm_event=result, updates=0, external_bytes=0, self_bytes=0,
            internal_ticks=e.joint_internal_ticks)
