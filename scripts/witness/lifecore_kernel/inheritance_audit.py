"""Read-only boundary audit of the frozen LC17 compiler, not a new producer."""
import hashlib
import json
from pathlib import Path
import subprocess

import sympy as sp

from . import metered_material as mm

ROOT = Path(__file__).resolve().parents[3]
FREEZE = '483b4c5b'


def audit():
    files = {}
    for name in ('metered_material', 'unified_body', 'future_use', 'unified_material'):
        path = Path(__file__).with_name(name + '.py')
        ref = FREEZE + ':' + path.relative_to(ROOT).as_posix()
        blob = subprocess.check_output(['git', 'show', ref], cwd=ROOT)
        # Only the certificate source is executed by this frozen audit.
        # Other hashes identify historical blobs, not the growing worktree.
        if name == 'metered_material' and path.read_bytes().replace(b'\r\n', b'\n') != blob.replace(b'\r\n', b'\n'):
            raise ValueError('changed since freeze: ' + name)
        files[name] = hashlib.sha256(blob).hexdigest()

    a, b = mm._GATES_SYM
    base = mm._BASE_SYM[0]
    # Start with the compiler's own accepted certificates, not a hand-picked coefficient.
    proofs = {(i, j): [c for c in mm.REL_GRAMMAR if mm.certify_symbolic_identity(i, j, c)]
              for i in range(2) for j in range(2)}
    root, = proofs[0, 0]
    coeff = mm.rel_coeff(root, a, b)

    def change(x):
        return sp.expand(a * (1 - a) * sp.diff(x, a))

    rows = []
    actual, factor = base, sp.Integer(1)
    for order in range(1, 5):
        actual = change(actual)
        factor = sp.expand(change(factor) + coeff * factor)
        if sp.expand(actual - factor * base) != 0:
            raise ArithmeticError(order)
        matches = [c for c in mm.REL_GRAMMAR
                   if sp.expand(actual - mm.rel_coeff(c, a, b) * base) == 0]
        rows.append(dict(order=order, multiplier=str(factor), matches=matches))
    return dict(frozen=FREEZE, blob_sha256=files, candidates=len(mm.REL_GRAMMAR),
                accepted={str(key): val for key, val in proofs.items()}, alpha_on_A=rows,
                scope='Representation by ONE current coefficient, not arbitrary programs. '
                      'Orders above one are computed by the auditor only.')


if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
