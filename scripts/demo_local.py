from __future__ import annotations

import json
import time
from pathlib import Path

import httpx


API_BASE = "http://127.0.0.1:8000"


def wait_for_status(
    client: httpx.Client,
    run_id: str,
    target_statuses: set[str],
    timeout_seconds: float = 300.0,
    poll_interval: float = 2.0,
) -> dict:
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        resp = client.get(f"{API_BASE}/api/runs/{run_id}")
        resp.raise_for_status()
        payload = resp.json()
        progress = payload.get("generation_progress", {})
        current_title = progress.get("current_section_title")
        completed = progress.get("completed_sections")
        total = progress.get("total_sections")
        phase = progress.get("phase")
        if payload["status"] == "processing" and phase:
            suffix = f" | phase={phase}"
            if current_title:
                suffix += f" | section={current_title}"
            if total:
                suffix += f" | progress={completed}/{total}"
            print(f"Polling {run_id}: {payload['current_step']}{suffix}")
        if payload["status"] in target_statuses:
            return payload
        time.sleep(poll_interval)
    raise TimeoutError(f"Run {run_id} did not reach {target_statuses} within {timeout_seconds} seconds.")


def main() -> None:
    demo_path = Path(__file__).resolve().parent.parent / "demo" / "conflicting_company_texts.json"
    payload = json.loads(demo_path.read_text(encoding="utf-8"))

    with httpx.Client(timeout=30.0) as client:
        health = client.get(f"{API_BASE}/healthz")
        health.raise_for_status()

        create_resp = client.post(f"{API_BASE}/api/runs", json=payload)
        create_resp.raise_for_status()
        created = create_resp.json()
        run_id = created["run_id"]
        print(f"Created run: {run_id} ({created['status']}/{created['current_step']})")

        status = wait_for_status(client, run_id, {"awaiting_review", "failed"})
        print(f"Status after background create: {status['status']} ({status['current_step']})")
        if status["status"] == "failed":
            raise RuntimeError(f"Run failed during create phase: {status['error']}")

        state_resp = client.get(f"{API_BASE}/api/runs/{run_id}/state")
        state_resp.raise_for_status()
        state = state_resp.json()
        print(f"Evidence items: {len(state['evidence_items'])}")
        print(f"Conflicts: {len(state['conflicts'])}")

        actions = []
        for conflict in state["conflicts"]:
            actions.append(
                {
                    "action_type": "resolve_conflict",
                    "target_id": conflict["id"],
                    "detail": {
                        "resolution": "keep_a",
                        "user_rationale": "Prefer the issuer-reported figure for the MVP demo.",
                    },
                }
            )
            print(f"Resolving conflict {conflict['id']} by keeping {conflict['item_a_id']}.")

        resume_resp = client.post(
            f"{API_BASE}/api/runs/{run_id}/resume",
            json={"approved": True, "actions": actions},
        )
        resume_resp.raise_for_status()

        final_status = wait_for_status(client, run_id, {"completed", "failed"})
        print(f"Status after background resume: {final_status['status']} ({final_status['current_step']})")
        if final_status["status"] == "failed":
            raise RuntimeError(f"Run failed during resume phase: {final_status['error']}")

        export_resp = client.get(f"{API_BASE}/api/runs/{run_id}/export")
        export_resp.raise_for_status()
        exported = export_resp.json()

        print("\n=== Citation Check Summary ===")
        print(json.dumps(exported["citation_check"], ensure_ascii=False, indent=2))
        print("\n=== Memo Preview ===")
        print(exported["markdown"][:1200])


if __name__ == "__main__":
    main()
