"""Bounded joint interaction proposal with exact scope and receipt identity.

Pure finite selector, no dispatch/network, no checkpoint or policy writes.
Use select() over alternatives with calibrated scores in the same units;
do not compare rows scored under unrelated recipient-conditioned logits.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
import json

@dataclass(frozen=True)
class Context:
    concern: str | None
    version: int
    premises: tuple[str, ...] = ()

@dataclass(frozen=True)
class Proposal:
    recipients: tuple[str, ...]
    # This is a generation-time scope, not a semantic capability assertion.
    generated_for: tuple[str, ...]
    references: tuple[str, ...]
    payload: bytes
    context: Context
    base_value: float
    channel: str = 'speak'
    draft_index: int = -1

    @property
    def compatible(self):
        return (self.channel == 'speak' and bool(self.payload)
                and len(set(self.recipients)) == len(self.recipients)
                and len(set(self.generated_for)) == len(self.generated_for)
                and set(self.recipients) == set(self.generated_for))

    @property
    def digest(self):
        key = [self.channel, self.recipients, self.generated_for, self.references,
               self.payload.hex(), self.context.concern, self.context.version, self.context.premises]
        return sha256(json.dumps(key, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()

@dataclass(frozen=True)
class Judgement:
    # Predicted effect for this exact frozen full proposal, in base_value units.
    proposal_digest: str
    evidence_id: str
    gain: float

def select(rows, judgements=(), *, admitted=(), wait_value=None):
    """Max over evaluated alternatives. Unknown utility remains unknown.

    Evidence can change *which already evaluated tuple* wins, never mutate its
    address, draft, or references in place. No judgement applies to another
    concern revision or an alternative constructively differing in one field.
    """
    allow = frozenset(admitted)
    corrections = {}
    for j in judgements:
        if j.evidence_id not in allow:
            continue
        if not isfinite(j.gain):
            raise ValueError('nonfinite evidence gain')
        k = (j.proposal_digest, j.evidence_id)
        if k in corrections:
            if corrections[k] != j.gain:
                raise ValueError('conflicting repeated judgement')
        corrections[k] = j.gain
    gains = {}
    for (digest, _), gain in corrections.items():
        gains[digest] = gains.get(digest, 0.) + gain
    candidates = []
    for row in rows:
        if not row.compatible:
            continue
        score = row.base_value + gains.get(row.digest, 0.)
        if not isfinite(score):
            continue
        candidates.append((score, row))
    if not candidates:
        return None
    score, row = max(candidates, key=lambda pair: pair[0])
    return row if wait_value is None or score > wait_value else None

@dataclass(frozen=True)
class Issued:
    action_id: str
    proposal: Proposal

def admits_reply(issued, *, event_id, reply_to, producer, consumed, complete, already_used):
    """Receipt is an eligibility witness, not an outcome utility label."""
    return (bool(event_id) and tuple(reply_to) == (issued.action_id,)
            and producer in issued.proposal.recipients and consumed and complete
            and (event_id, issued.action_id, issued.proposal.digest) not in already_used)

def restrict_native_logits(logits, proposals, recipients):
    """Conditional support for the *observed* route; no cross-route scores."""
    import torch
    target = tuple(recipients)
    eligible = torch.as_tensor([
        len(target) <= 1 and target == (() if p.get('object') is None else (p['object'],))
        and bool(p['words']) for p in proposals
    ], device=logits.device, dtype=torch.bool) & torch.isfinite(logits)
    return logits.masked_fill(~eligible, float('-inf')) if bool(eligible.any()) else None

def shadow_native(logit_values, drafts, decision, concern, selected):
    """Read-only hook for native _select_contact_draft. Never modifies live policy."""
    recipients = tuple(decision.get('intended_recipients', ()))
    # Take every byte interval and its originating request identity, not just a tag.
    refs = tuple(sha256(json.dumps(ref, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                 for ref in decision.get('references', ()))
    ctx = Context((concern or {}).get('identity'), int((concern or {}).get('version', 0)))
    rows = [Proposal(recipients, () if d.get('object') is None else (d['object'],),
                     refs, bytes(d['words']), ctx, float(v), draft_index=i)
            for i,(d,v) in enumerate(zip(drafts,logit_values,strict=True))]
    sampled = rows[selected]
    # Validate old issued sample if it was already admissible, rather than
    # silently changing the native sampling contract to argmax.
    result = sampled if sampled.compatible and isfinite(sampled.base_value) else select(rows)
    return dict(status=('replan' if result is None else
                        'keep' if result.draft_index==selected else 'alternate'),
                selected=None if result is None else result.draft_index,
                proposal_digest=None if result is None else result.digest,
                concern=ctx.concern, concern_version=ctx.version,
                recipients=list(recipients), reference_count=len(refs))

import argparse, collections, json, math, zipfile
from dataclasses import replace
def main(path):
 with zipfile.ZipFile(path) as z:
  logs = [json.loads(l) for l in z.read('metrics.jsonl').splitlines() if l.strip()]
 picks={}; counter=collections.Counter(); sub=collections.defaultdict(collections.Counter); details={}
 for r in logs:
  w=r.get('event_world') or {}
  slate=w.get('conditioned_drafts')
  if not slate or not r.get('spoke'):continue
  t=r['learning_trace']['situation']; u=r.get('shared_unknown') or {}
  scope=tuple(w.get('recipients') or ())
  group='public' if not scope else 'single' if len(scope)==1 else 'multi'
  ctx=Context(u.get('identity'),int(u.get('version') or 0))
  refs=tuple(t.get('reference_event_ids') or ())
  rows=[Proposal(scope, () if d.get('object') is None else (d['object'],),
                 refs, bytes.fromhex(d['words']), ctx,
                 math.log(p) if p>0 else -math.inf,draft_index=i)
        for i,(d,p) in enumerate(zip(slate['candidates'],slate['probabilities'],strict=True))]
  old=rows[slate['selected']]
  old_exact=old.payload==bytes.fromhex(r.get('utterance_hex') or '')
  # Do not treat primary log equality as authorization to reuse an alternate's
  # evidence receipt: different words belong to a different action.
  if old.compatible and old_exact and math.isfinite(old.base_value):
   keep=old
  else:
   # The native row conditions on the stored route, not on counterfactual routing.
   keep=select(rows)
  if keep is None:
   result='needs_new_joint_proposal'
  elif keep.draft_index==old.draft_index and old_exact:
   result='exact_keep'
  else:
   result='alternate_on_recorded_route'
  picks[r['cycle']]=(old,keep,rows)
  sub[group][result]+=1;counter[result]+=1
  if r['cycle'] in (16042,16101):
   details[r['cycle']] = dict(result=result,route=scope,old_scope=old.generated_for,
                              alternative_scopes=[p.generated_for for p in rows],
                              references=len(refs))
 for group,x in sub.items():print(group,dict(x))
 print('total',dict(counter)); print('target_cases',json.dumps(details,ensure_ascii=False))
 # Mechanism witness on real recipient/draft templates, but *controlled* value/evidence.
 # Historical conditional scores cannot be compared across routes.
 x0,x1,_=picks[16042]
 a=replace(x0,recipients=x0.generated_for,base_value=1.0)
 _,_,opts=picks[16101]
 b=replace(opts[1],recipients=opts[1].generated_for,context=a.context,base_value=0.9)
 assert (a.recipients,a.payload,a.references)!=(b.recipients,b.payload,b.references)
 unrelated=Judgement(b.digest,'unrelated-evidence',1.0)
 relevant=Judgement(b.digest,'admitted-local-evidence',.2)
 assert select([a,b])==a
 assert select([a,b],[unrelated],admitted={'admitted-local-evidence'})==a
 assert select([a,b],[relevant],admitted={'admitted-local-evidence'})==b
 newer=replace(b,context=replace(b.context,version=b.context.version+1))
 assert select([a,newer],[relevant],admitted={'admitted-local-evidence'})==a
 assert select([a,b],wait_value=1.0) is None
 issued=Issued('action:1195',x0)
 # A changed tuple must not reuse the old action's historical feedback.
 event=dict(event_id='reply-unit-test',reply_to=('action:1195',),
            producer=x0.recipients[0],consumed=True,complete=True,already_used=set())
 assert admits_reply(issued,**event)
 assert not admits_reply(Issued('counterfactual-not-issued',a),**event)
 assert not admits_reply(issued,**dict(event,complete=False))
 assert not admits_reply(issued,**dict(event,already_used={(event['event_id'],issued.action_id,issued.proposal.digest)}))
 assert len(picks)==51
 print('controlled evidence, unrelated control, concern version and receipt tests passed')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('logs');main(p.parse_args().logs)
