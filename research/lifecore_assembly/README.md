# Lifecore traceable assembly

This research branch is based on 21c830d224c21b8cdd895114e910750005b9f93f. The original V-GOB branch and active body are untouched. The CSV under `../../docs/information_boltzmann/lifecore_assembly/` is the stable-ID master; the XLSX is its synchronized view.

Complete original research archives are in `archives/`. Threeway is byte-preserved in eight binary parts because one large connector blob upload failed. From this directory reconstruct and verify:

```sh
cat archives/Lifecore-threeway-assembly.zip.part0[0-7] > archives/Lifecore-threeway-assembly.zip
sha256sum -c ARCHIVES.sha256
```

The reconstructed ZIP SHA-256 must be 7125fff9b676d8c49509f1f194c88ae196f3826e8a9b305728f26fb75650c675; original Git blob SHA f5d709e1c3e3a16928fd44e0a266c8bf860724c1. Each part was verified against its local Git blob SHA. No LFS dependency. The online ZIP is a delta to a fresh extraction of threeway, not a replacement for a running body. See `online/README.md` for replay. Readable source mirrors are supplied for review; archives contain historical dependencies, full results and replay scripts.

LC09 advanced to actual integration; LC21 remains open. The online feedback policy failed to improve NLL and increased cost; retain original default policy. Do not infer a completed life body or physical efficiency from this finite witness.
