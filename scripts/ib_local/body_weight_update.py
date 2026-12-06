"""Execute actual body optimizer steps and their enclosing write policy."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from scripts.ib_local.revision_rules import Revision, revision_of


@dataclass
class UpdateCount:
    value: int = 0


_UPDATE_COUNT = ContextVar('body_optimizer_update_count', default=None)
_WRITE = ContextVar('body_optimizer_write_observation', default=None)


@contextmanager
def count_optimizer_updates(engine):
    """Count this run's successful optimizer calls without persisting the observer."""
    counter = UpdateCount()
    optimizer = engine.optimizer
    register_hook = getattr(optimizer, 'register_step_post_hook', None)

    def after_step(optimizer, args, kwargs):
        counter.value += 1

    if register_hook is not None:
        close = register_hook(after_step).remove
    else:
        # External optimizer adapters may only expose step().
        original = optimizer.step
        owned = 'step' in vars(optimizer)

        def counted_step(*args, **kwargs):
            result = original(*args, **kwargs)
            counter.value += 1
            return result

        optimizer.step = counted_step

        def close():
            if owned:
                optimizer.step = original
            else:
                del optimizer.step

    token = _UPDATE_COUNT.set((engine, counter))
    try:
        yield counter
    finally:
        _UPDATE_COUNT.reset(token)
        close()


def step_optimizer(engine, *, before=None):
    """The step sees its final gradients. Applied displacement is observed after projection."""
    tracked = _UPDATE_COUNT.get()
    counter = tracked[1] if tracked is not None and tracked[0] is engine else None
    count_before = counter.value if counter is not None else 0
    observation = _WRITE.get()
    if observation is not None and observation.engine is engine:
        result = observation.step(engine.optimizer.step, before=before)
    else:
        if before is not None:
            before()
        result = engine.optimizer.step()
    # The historical optimizers can be adopted by switching classes on the
    # existing AdamW instance. Some such steps bypass PyTorch's hook wrapper.
    if counter is not None and counter.value == count_before:
        counter.value += 1
    from scripts.ib_local.lifecore_change import active_causal_lineage, record_lineage_event
    if active_causal_lineage() is not None:
        model = getattr(engine, 'model', engine)
        detail = {"update_count": int(counter.value) if counter is not None else 0}
        association = getattr(model, '_association_ref', None)
        if association is not None:
            detail['association'] = {'id': association.obj_id, 'version': association.version}
        record_lineage_event(
            model, kind="continuous_optimizer", detail=detail,
        )
    return result


@contextmanager
def protect_body_update(engine, *, outcome=None, observe_write=False):
    """Enclose the native update, including backward when the saved rule projects gradients."""
    from scripts.ib_local.encoder_subspace_metric import apply_to_step

    if not observe_write or revision_of(engine) < Revision.THREE_TIER:
        with apply_to_step(engine):
            yield
        return

    from scripts.ib_local.three_tier_gate import WriteObservation

    revision = outcome.get('shared_revision_learning') if outcome is not None else None
    observation = WriteObservation(engine, revision)
    token = _WRITE.set(observation)
    try:
        with apply_to_step(engine):
            yield
    finally:
        _WRITE.reset(token)
    observation.finish()
