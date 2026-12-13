"""Compare variable receipt depth with the archived two-receipt rule."""
from collections import Counter
import json
import sys
from pathlib import Path

from .receipt_path import VariablePath, carrier, compile_cycle, run


def study():
    baseline = Path(__file__).resolve().parents[3]/'results/published/v_gob_receipt_path_20261213.json'
    live,b = carrier()
    plans = compile_cycle()
    streams, traces = [], []
    for old in json.loads(baseline.read_text(encoding='utf-8'))['streams']:
        row = run(live,b,plans,old['seed'],old['world'],'evidence',factory=VariablePath)
        visits = row.pop('visits')
        starts = [v for v in visits if v['quote'] and v['quote']['path']=='start']
        row['lengths'] = dict(Counter(str(v['quote']['length']) for v in starts))
        streams.append(row)
        for j,start in enumerate(visits):
            quote = start['quote']
            if quote and quote['path']=='start' and quote['length']>2:
                part = visits[j:j+quote['length']+1]
                if len(part)==quote['length']+1:
                    traces.append(dict(seed=row['seed'],world=row['world'],visits=part))
    return dict(streams=streams,traces=traces)


if __name__=='__main__':
    text = json.dumps(study(),indent=2,allow_nan=False)
    with Path(sys.argv[1]).open('x',encoding='utf-8') as out:
        out.write(text+'\n')
