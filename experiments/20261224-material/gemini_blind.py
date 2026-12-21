"""For Gemini only. Feed the independent shadow registry on stdin. No file output."""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.exam.families import validate,apply_relation
from audit import blind


def run(doc):
    specs = [x["relation"] for x in doc["families"]]
    assert specs and doc["schema"]==1
    for spec in specs:
        validate(spec)
    return blind([lambda x,s=s:apply_relation(s,x) for s in specs])


if __name__=="__main__":
    try:
        totals = run(json.load(sys.stdin))
    except Exception:
        sys.exit("Unsupported input; do not return the data or a trace.")
    print(json.dumps(totals,sort_keys=True))
