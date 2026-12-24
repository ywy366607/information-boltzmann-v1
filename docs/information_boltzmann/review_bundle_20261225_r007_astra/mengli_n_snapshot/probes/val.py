"""Held-out English text for the retention probe: first 16 KiB of LAMBADA validation passages."""
import pyarrow.parquet as pq

def validation_bytes(n=16384):
    t = pq.read_table('D:/information-boltzmann-v1/data/cgb_eval_lambada/validation.parquet')
    col = [c for c in t.column_names if t.schema.field(c).type == 'string'][0]
    out = bytearray()
    for s in t.column(col).to_pylist():
        out += (s.strip() + '\n').encode('utf-8')
        if len(out) >= n:
            break
    return bytes(out[:n])
