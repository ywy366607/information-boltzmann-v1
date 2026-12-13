"""Run with python -B -m scripts.witness.v_gob.production_report > FILE."""
import json
from . import generated_credit, means_graph, means_history
from .production import first_use
from ..use_time_report import module, read_trace


def finance():
    totals = means_history.finance()
    for cap, filename in [('22','credit_21_cap22.json.gz'), ('28','credit_21.json.gz')]:
        for summary, (_, rows) in zip(totals[cap]['flows'], read_trace(module('V21.28')/filename), strict=True):
            events, reads = [], set()
            for i, row in enumerate(rows):
                if row['refresh']:
                    events.append((('basis', i), (i-1,)))
                    reads.add(('basis', i))
                events.append((i, (i-1,)))
            summary['shadow_with_later_reader'] = sum(
                first_use(events, i, reads) is not None for i, r in enumerate(rows) if r['shadow'])
        totals[cap]['total']['shadow_with_later_reader'] = sum(
            r['shadow_with_later_reader'] for r in totals[cap]['flows'])
    return totals


def report():
    return dict(graph=means_graph.run_graph(module), wallets=finance(),
                parameter_masks=means_history.parameters(), generated=generated_credit.run())


if __name__ == '__main__':
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
