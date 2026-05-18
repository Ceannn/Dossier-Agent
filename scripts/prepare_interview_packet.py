from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parent.parent


def _run(command: list[str], *, output_dir: Path) -> dict:
    started = perf_counter()
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    record = {
        "command": command,
        "returncode": completed.returncode,
        "elapsed_seconds": round(perf_counter() - started, 2),
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-3000:],
    }
    if len(command) >= 4 and command[0] == sys.executable and command[1:3] == ["-m", "pytest"]:
        safe_name = "pytest"
    elif len(command) > 1 and command[0] == sys.executable:
        safe_name = Path(command[1]).stem.replace("run_", "")
    else:
        safe_name = Path(command[0]).stem
    (output_dir / f"{safe_name}.stdout.txt").write_text(completed.stdout, encoding="utf-8")
    (output_dir / f"{safe_name}.stderr.txt").write_text(completed.stderr, encoding="utf-8")
    return record


def _copy_if_exists(source: Path, dest: Path) -> None:
    if source.exists():
        shutil.copy2(source, dest)


def _summary_markdown(records: list[dict], output_dir: Path) -> str:
    status_lines = [
        f"- `{ ' '.join(record['command']) }`: returncode={record['returncode']} elapsed={record['elapsed_seconds']}s"
        for record in records
    ]
    artifacts = sorted(path.name for path in output_dir.iterdir() if path.is_file())
    return "\n".join(
        [
            "# Dossier Agent Interview Packet",
            "",
            "## Run Summary",
            *status_lines,
            "",
            "## Artifacts",
            *[f"- `{name}`" for name in artifacts],
            "",
            "## Recommended Opening",
            (
                "Dossier Agent is an evidence-governed research workflow. "
                "The demo focuses on auditability, deterministic fallbacks, failure injection, "
                "and confidence budgeting rather than generic chatbot behavior."
            ),
            "",
            "## Demo Path",
            "1. Open `interview_demo.md`.",
            "2. Show the Flight Recorder replay fingerprint and step hashes.",
            "3. Show Confidence Budget: completed output can still be blocked.",
            "4. Show `resilience_chaos.json` and `realistic_stress.json`.",
            "5. Open `system_design.md` for Mermaid architecture diagrams.",
        ]
    ).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a one-directory interview packet.")
    parser.add_argument("--out-dir", default="/tmp/dossier_interview_packet")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.out_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    interview_json = output_dir / "interview_demo.json"
    interview_md = output_dir / "interview_demo.md"
    chaos_json = output_dir / "resilience_chaos.json"
    stress_json = output_dir / "realistic_stress.json"

    records: list[dict] = []
    if not args.skip_tests:
        records.append(_run([sys.executable, "-m", "pytest", "-q"], output_dir=output_dir))
    records.extend(
        [
            _run(
                [
                    sys.executable,
                    "scripts/run_interview_demo.py",
                    "--json-out",
                    str(interview_json),
                    "--markdown-out",
                    str(interview_md),
                ],
                output_dir=output_dir,
            ),
            _run(
                [sys.executable, "scripts/run_resilience_chaos.py", "--json-out", str(chaos_json)],
                output_dir=output_dir,
            ),
            _run(
                [sys.executable, "scripts/run_realistic_stress_scenarios.py", "--json-out", str(stress_json)],
                output_dir=output_dir,
            ),
        ]
    )
    _copy_if_exists(ROOT / "docs" / "demo_scenarios.md", output_dir / "demo_scenarios.md")
    _copy_if_exists(ROOT / "docs" / "system_design.md", output_dir / "system_design.md")

    summary = {
        "passed": all(record["returncode"] == 0 for record in records),
        "records": records,
        "output_dir": str(output_dir),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "README.md").write_text(_summary_markdown(records, output_dir), encoding="utf-8")

    print("== Interview Packet ==")
    print(f"output_dir={output_dir}")
    for record in records:
        status = "PASS" if record["returncode"] == 0 else "FAIL"
        print(f"{status} {' '.join(record['command'])} elapsed={record['elapsed_seconds']}s")
    print(f"summary={output_dir / 'README.md'}")
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
