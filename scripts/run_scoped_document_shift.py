"""Compare reused and direct navigation across two real document editions."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import re
import subprocess
import time
from unittest.mock import patch

import torch

from scripts.ib_local import event_world_runtime as event
from scripts.ib_local.event_world_ledger import ActionPlan, AttentionPlan
from scripts.ib_local.finite_use_value import configure_revision_learning
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.unified_world_port import UnifiedWorldPort
from scripts.ib_local.event_participation import event_participation


class Edition:
    def __init__(self, raw):
        raw = raw.replace(b'\r\n', b'\n')
        self.raw = raw
        self.sections = [(m.start(), int(m[1])) for m in re.finditer(rb'^## (\d+)\. ', raw, re.M)]
        self.positions = [o for o, _ in self.sections]
        self.starts = {j: o for o, j in self.sections}

    def read(self, command):
        kind, number = command.split()
        number = int(number)
        pos = self.starts[number] if kind == 'Find' else number
        i = bisect_right(self.positions, pos)-1
        if i < 0 or pos >= len(self.raw):
            return 'Outside the numbered sections.'
        start, section = self.sections[i]
        return f'{section} {start} {pos}\n' + self.raw[pos:pos+180].decode('utf-8', 'replace')


def arm(source, older, edition, work, share):
    start = time.perf_counter()
    work.mkdir(parents=True, exist_ok=False)
    loaded = load_strict_engine(source, work, temp_dir=work/'runtime', warm_runtime=False)
    e = loaded.engine
    archive = e.model._causal_archive
    try:
        configure_revision_learning(e, loaded.config, schema=8)
        base = e.world
        port = UnifiedWorldPort(base, caregiver=None, auto_commit=False)
        state = base.state_dict()
        state.update(getattr(base, 'retained', None) or {})
        port.load_state_dict(state)
        port.attach_engine(e)
        port.leave_scene('mother')
        owner = 'versioned-manual'
        port.register_object(owner, edition.read)
        adapter = port.attach_event_world_v21()
        e.world = port
        rows = []
        life = time.perf_counter()

        def contact(command):
            tick = time.perf_counter()
            now = adapter.store.clocks.world_time+1
            cmd = command.encode()
            issued = adapter.dispatch(ActionPlan(operation='speak', intended_recipients=(owner,),
                payload_bytes=cmd), idempotency_key=f'edition-{len(rows)}', now=now)
            heard = []

            def select(_engine, world, budget, now=None):
                plan = AttentionPlan((owner,))
                batch = world.consume(plan, budget_bytes=budget, now=now)
                heard.append(batch)
                return batch, plan, dict(decision_id=None, selected_object_ids=[owner])

            event_participation(e)['phase'] = 'receive'
            directions = torch.randn(e.model.encoder.out_features, 32, device=e.device)
            with patch.object(event, 'select_input', select):
                row = event.step(e, directions, now=now+.01)
            batch, = heard
            span, = batch.spans
            assert span.reply_to_action_ids == (issued['action_id'],)
            payload = bytes(batch.payload[span.byte_start:span.byte_end])
            reply = tuple(map(int, payload.splitlines()[0].split()))
            rows.append(dict(command=command, reply=reply, event=span.event_id,
                             updates=row['updates'], sent=len(cmd), received=len(payload),
                             seconds=time.perf_counter()-tick))
            return reply

        first = contact('Find 3')
        shift = first[1]-older.starts[3] if share else None
        local = {}
        resolved = []
        for target in (4, 5, 2):
            if share:
                pos = local.get(target, older.starts[target]+shift)
                reply = contact(f'Read {pos}')
                if reply[0] != target or reply[1] != pos:
                    reply = contact(f'Find {target}')
                    local[target] = reply[1]
            else:
                reply = contact(f'Find {target}')
            assert reply[0] == target and reply[1] == reply[2]
            resolved.append(reply[1])
        result = dict(source=loaded.source_sha, cycle=loaded.cycle, share=share, shift=shift,
                      local=local, resolved=resolved, contacts=rows,
                      preparation_seconds=life-start, life_seconds=time.perf_counter()-life,
                      paid_calls=0, scripted=True)
        (work/'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        return result
    finally:
        archive.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('document')
    p.add_argument('work', type=Path)
    p.add_argument('--direct', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(1)
    older = Edition(subprocess.check_output(['git', 'show', 'HEAD:'+a.document]))
    latest = Edition(Path(a.document).read_bytes())
    print(json.dumps(arm(a.source, older, latest, a.work, not a.direct)), flush=True)
