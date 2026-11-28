"""Compile and audit the generative-learning mathematical contracts; no body/world calls.

Uses the repository's pinned Lean toolchain and the existing trust-audit source
scanner. Each declaration is also checked through Lean's `#print axioms`.
Outputs compile transcripts and a machine-readable manifest under scratch.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
LEAN_ROOT = ROOT / "lean" / "CGBAxioms"
MODULES = (
    "GenerativeLearningSpectral",
    "GenerativeLearningStatistics",
    "GenerativeLearningResource",
)
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
RUNTIME_REFERENCES = {
    "scripts/ib_local/generative_contract_runtime.py": (
        "def freeze_prediction(", "def student_overlap_upper(",
        "def freeze_resource_rate(", "def linearize_functional_transition(",
    ),
    "scripts/ib_local/primal_sufficient_stats.py": (
        "class PrimalSufficientStats", "def from_design(", "def primal_posterior(",
    ),
    "scripts/ib_local/stage2_generative_templates.py": (
        "def program_joint_log_likelihood(", "def update_frame_with_evidence(",
        "def measure_template_counterfactual_contributions(",
    ),
    "scripts/ib_local/compositional_contracts.py": ("class ScoreQuantity",),
    "scripts/ib_local/stage3_autocatalytic_loop.py": (
        "def proposal_distribution(", "def allocate_local_plasticity_budgets(",
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "scratch" / "cgb_generative_learning_formal_20261128")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    task_tmp = out / "tmp"
    task_tmp.mkdir(exist_ok=True)
    env = dict(os.environ, LEAN_NUM_THREADS="1", TEMP=str(task_tmp), TMP=str(task_tmp))
    lake = shutil.which("lake")
    if lake is None:
        raise RuntimeError("lake is required; use the repository's pinned Lean toolchain")

    audit_spec = importlib.util.spec_from_file_location("cgb_existing_lean_audit", LEAN_ROOT / "scripts" / "audit.py")
    audit = importlib.util.module_from_spec(audit_spec)
    assert audit_spec.loader is not None
    audit_spec.loader.exec_module(audit)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    report = dict(scope="Lean mathematical contracts and source bindings only",
                  optimizer_updates=0, world_calls=0, gpu_calls=0, body_checkpoint_reads=0,
                  git_commit=commit, modules=[], runtime_references={})
    for rel, signatures in RUNTIME_REFERENCES.items():
        data = (ROOT / rel).read_bytes()
        source = data.decode("utf-8-sig")
        missing = [sig for sig in signatures if sig not in source]
        if missing:
            raise RuntimeError(f"runtime binding missing in {rel}: {missing}")
        report["runtime_references"][rel] = dict(sha256=hashlib.sha256(data).hexdigest(),
                                                signatures=list(signatures))

    all_ok = True
    for module in MODULES:
        path = LEAN_ROOT / "reviews" / f"{module}.lean"
        raw = path.read_bytes()
        source = raw.decode("utf-8-sig")
        source_issues = audit.source_errors(source)
        names = re.findall(r"^theorem\s+([A-Za-z0-9_]+)", audit.code_only(source), re.MULTILINE)
        namespace = f"CGB.{module}"
        audit_source = out / f"{module}_axioms.lean"
        audit_source.write_text(source + "\n" + "\n".join(
            f"#print axioms {namespace}.{name}" for name in names) + "\n", encoding="utf-8")
        command = [lake, "env", "lean", "-M", "2048", str(audit_source)]
        start = time.monotonic()
        proc = subprocess.run(command, cwd=LEAN_ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        transcript = proc.stdout
        (out / f"{module}.log").write_text(transcript, encoding="utf-8")
        found = re.findall(r"depends on axioms:\s*\[([^\]]*)\]", transcript, re.DOTALL)
        axioms = {token.strip() for group in found for token in group.split(",") if token.strip()}
        audited_count = len(found) + len(re.findall(r"does not depend on any axioms", transcript))
        unexpected = sorted(axioms - ALLOWED_AXIOMS)
        ok = proc.returncode == 0 and not source_issues and not unexpected and audited_count == len(names)
        result = dict(module=module, source=str(path.relative_to(ROOT)).replace("\\", "/"),
                      sha256=hashlib.sha256(raw).hexdigest(), theorem_count=len(names), theorems=names,
                      compiler_exit_code=proc.returncode, elapsed_seconds=time.monotonic() - start,
                      source_issues=source_issues, axioms=sorted(axioms), unexpected_axioms=unexpected,
                      audited_theorem_count=audited_count, passed=ok)
        report["modules"].append(result)
        all_ok = all_ok and ok
        print(f"{module}: {len(names)} theorems, exit={proc.returncode}, trust={ok}", flush=True)
        if not ok:
            print(transcript[-10000:], flush=True)
    report["passed"] = all_ok
    report["theorem_count"] = sum(row["theorem_count"] for row in report["modules"])
    report_path = out / "verification.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(report_path, flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
