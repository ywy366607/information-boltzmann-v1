"""Private v21 instance of active window contraction on a real document."""
import argparse
from bisect import bisect_right
import hashlib
import json
from pathlib import Path
import re
import time
from unittest.mock import patch

import torch

from scripts.ib_local.conditional_recalibration import DocumentCondition
from scripts.ib_local import event_world_runtime as event
from scripts.ib_local.event_world_ledger import ActionPlan, AttentionPlan
from scripts.ib_local.life_runtime import load_strict_engine
from scripts.ib_local.unified_world_port import UnifiedWorldPort
from scripts.ib_local.event_participation import event_participation


class Document:
    def __init__(self, path):
        self.raw = path.read_bytes()
        self.sections = [(m.start(), int(m[1]), m[0].decode('utf-8')) for m in
                         re.finditer(rb'^## ([0-9]+)\. [^\r\n]+', self.raw, re.M)]
        self.starts = [p for p, _, _ in self.sections]
        orders = [n for _, n, _ in self.sections]
        if not orders or orders != sorted(set(orders)):
            raise ValueError('document needs strictly increasing numbered major sections')

    def read(self, command):
        if command == 'Open the document.':
            return f'Document size: {len(self.raw)} bytes. Numbered sections are in reading order.'
        match = re.fullmatch(r'Read at byte ([0-9]+)\.', command)
        if not match or int(match[1]) >= len(self.raw):
            return 'That position is not in the document.'
        pos = int(match[1]); i = bisect_right(self.starts, pos) - 1
        _, number, title = self.sections[i] if i >= 0 else (0, 0, 'Front matter')
        passage = self.raw[pos:pos+100].decode('utf-8', 'replace')
        return f'Byte {pos}; section {number}.\n{title}\n{passage}'


def run(source, path, work, sections):
    start = time.perf_counter(); work.mkdir(parents=True, exist_ok=False)
    document = Document(path); indexed = time.perf_counter() - start
    torch.set_num_threads(1)
    loaded = load_strict_engine(source, work, temp_dir=work/'tmp', warm_runtime=False)
    engine = loaded.engine
    restored = time.perf_counter() - start - indexed
    results = []
    try:
        base = engine.world
        port = UnifiedWorldPort(base, caregiver=None, auto_commit=False)
        state = base.state_dict(); state.update(getattr(base, 'retained', None) or {})
        port.load_state_dict(state); port.attach_engine(engine)
        object_id = 'document-window'
        port.register_object(object_id, document.read, label='Document reader')
        adapter = port.attach_event_world_v21(); engine.world = port
        for section in sections:
            organ = DocumentCondition(section)
            engine.document_condition = organ
            rows = []; t0 = time.perf_counter()
            while (command := organ.action()) is not None:
                d0 = time.perf_counter()
                now = adapter.store.clocks.world_time + 1
                receipt = adapter.dispatch(ActionPlan(operation='speak', intended_recipients=(object_id,),
                    payload_bytes=command, parent_context_event_ids=(organ.parent,) if organ.parent else ()),
                    idempotency_key=f'window-{section}-{len(rows)}', now=now, latency_s=.01)
                heard = []
                def select(_engine, owner, budget, now=None):
                    plan = AttentionPlan((object_id,))
                    batch = owner.consume(plan, budget_bytes=budget, now=now)
                    heard.append(batch)
                    return batch, plan, dict(decision_id=None, selected_object_ids=[object_id])
                event_participation(engine)['phase'] = 'receive'
                directions = torch.randn(engine.model.encoder.out_features, 32, device=engine.device)
                with patch.object(event, 'select_input', select):
                    row = event.step(engine, directions, now=now+.02)
                batch, = heard
                span, = batch.spans
                if tuple(span.reply_to_action_ids) != (receipt['action_id'],):
                    raise RuntimeError('not the issued window response')
                received = bytes(batch.payload)
                if not organ.observe(received.decode('utf-8'), span.event_id):
                    raise RuntimeError('the actual read did not advance the learned window')
                rows.append(dict(action=receipt['action_id'], event=span.event_id,
                    command=command.decode(), read=received.decode('utf-8'),
                    window=[organ.window.lo, organ.window.hi], updates=row['updates'],
                    cost_seconds=time.perf_counter()-d0, sent=len(command), observed=len(received)))
                print(section, len(rows), rows[-1]['window'], rows[-1]['updates'], flush=True)
            # Gold address is evaluation-only. The reader never receives the task section.
            truth = next(pos for pos, idx, _ in document.sections if idx == section)
            results.append(dict(section=section, expected=truth, final=organ.window.lo, rows=rows,
                                seconds=time.perf_counter()-t0))
        result = dict(source_sha=loaded.source_sha, boundary=loaded.cycle, document=path.name,
                      document_sha=hashlib.sha256(document.raw).hexdigest(), indexed_bytes=len(document.raw),
                      indexing_seconds=indexed, restore_seconds=restored,
                      total_seconds=time.perf_counter()-start, tasks=results)
        (work/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    finally:
        engine.model._causal_archive.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path); parser.add_argument('document', type=Path)
    parser.add_argument('work', type=Path); parser.add_argument('sections', nargs='+', type=int)
    args = parser.parse_args()
    run(args.source, args.document, args.work, args.sections)
