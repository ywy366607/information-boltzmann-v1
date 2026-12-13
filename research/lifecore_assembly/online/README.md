# Apply this delta to a fresh copy of Lifecore-threeway-assembly

The root of this delta is the root of the previous extracted threeway package. Do not overwrite an active body or the original archive.

```sh
unzip Lifecore-threeway-assembly.zip -d lifecore-replay
unzip -o Lifecore-online-assembly.zip -d lifecore-replay/Lifecore-threeway-assembly
cd lifecore-replay/Lifecore-threeway-assembly
sha256sum -c online/manifest.sha256
bash online/reproduce.sh
python -m pytest -q online/test_online.py threeway/test_assembly.py
```

The delta includes the complete patched copy of `research/v2132_paid_continuation/paid.py` and `online/paid-hook.patch` for review. Do not apply the patch again after overlaying the complete file. Full real traces are in `online/results.json`. This is a controlled negative policy comparison, not a replacement for the prior default policy. Dependencies: the unchanged previous package, Python, NumPy and PyTorch; pytest for tests. See REPORT.zh.md and the stable assembly ledger.
