"""One shared document verification in a private provider-free v21 body."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from unittest.mock import patch

import torch

from scripts.ib_local import event_world_runtime as event
from scripts.ib_local.causal_relation_program import relation_features
from scripts.ib_local.event_world_ledger import ActionPlan, AttentionPlan
from scripts.ib_local.finite_use_value import configure_revision_learning
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.shared_unknown_bindings import _evidence
from scripts.ib_local.unified_world_port import UnifiedWorldPort
from scripts.ib_local.event_participation import event_participation


def run(source, document, work):
    start = time.perf_counter()
    work.mkdir(parents=True, exist_ok=False)
    raw = document.read_bytes()
    body = raw.decode('utf-8')
    paragraph = next(p for p in body.splitlines() if '三个角色共用原生维度' in p).strip()
    version = hashlib.sha256(raw).hexdigest()
    indexing = time.perf_counter() - start
    torch.set_num_threads(1)
    loaded = load_strict_engine(source, work, temp_dir=work/'runtime', warm_runtime=False)
    engine = loaded.engine
    archive = engine.model._causal_archive
    restored = time.perf_counter() - start
    try:
        configure_revision_learning(engine, loaded.config, schema=8)
        base = engine.world
        port = UnifiedWorldPort(base, caregiver=None, auto_commit=False)
        state = base.state_dict()
        state.update(getattr(base, 'retained', None) or {})
        port.load_state_dict(state)
        port.attach_engine(engine)
        port.leave_scene('mother')
        owner = 'native-geometry-manual'
        port.register_object(owner, lambda _: paragraph, label='Native geometry manual')
        adapter = port.attach_event_world_v21()
        engine.world = port
        now = adapter.store.clocks.world_time + 1
        query = b'Read the common role dimension in the native geometry section.'
        tick = time.perf_counter()
        issued = adapter.dispatch(ActionPlan(operation='speak', intended_recipients=(owner,),
            payload_bytes=query), idempotency_key='scoped-geometry-read', now=now)
        heard = []

        def select(_engine, world, budget, now=None):
            plan = AttentionPlan((owner,))
            batch = world.consume(plan, budget_bytes=budget, now=now)
            heard.append(batch)
            return batch, plan, dict(decision_id=None, selected_object_ids=[owner])

        event_participation(engine)['phase'] = 'receive'
        directions = torch.randn(engine.model.encoder.out_features, 32, device=engine.device)
        with patch.object(event, 'select_input', select):
            row = event.step(engine, directions, now=now+.01)
        batch, = heard
        span, = batch.spans
        if span.reply_to_action_ids != (issued['action_id'],) or span.producer_id != owner:
            raise RuntimeError('the scoped premise must be obtained from this actual response')
        received = bytes(batch.payload[span.byte_start:span.byte_end])
        d = int(re.search(r'当前 d=(\d+)', received.decode('utf-8'))[1])
        witnessed = (owner, version, d)
        acquisition = time.perf_counter() - tick

        # These three distinct historical situations were not used to acquire
        # the document condition. The actual model supplies the reference, not
        # the source text or the formula under test.
        cases = []
        tick = time.perf_counter()
        with torch.no_grad():
            model = engine.model
            for episode in (8673, 8674, 8675):
                fact = _evidence(archive, episode)[0]
                s, a, y = [model.encoder(v) for v in (fact.source, fact.action, fact.outcome)]
                for response in (None, y):
                    predicted = witnessed[2] * (2 if response is None else 3)
                    actual = relation_features(model, s, a, response).shape[-1]
                    cases.append(dict(episode=episode, with_response=response is not None,
                                      predicted=predicted, actual=actual, correct=predicted == actual))
        evaluation = time.perf_counter() - tick
        assert all(c['correct'] for c in cases)
        result = dict(boundary=loaded.cycle, source_sha=loaded.source_sha, learning_schema=8,
            action=issued['action_id'], receipt=span.event_id, scope=list(witnessed[:2]),
            queries=cases, updates=row['updates'], sent=len(query), received=len(received),
            shared_contacts=1, direct_contacts=1, direct_comparator='same direct paragraph access',
            indexing_seconds=indexing, preparation_seconds=restored,
            acquisition_seconds=acquisition, evaluation_seconds=evaluation,
            total_seconds=time.perf_counter()-start, autonomous=False, paid_calls=0)
        (work/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        return result
    finally:
        archive.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('document', type=Path)
    p.add_argument('work', type=Path)
    a = p.parse_args()
    print(json.dumps(run(a.source, a.document, a.work), ensure_ascii=False))
