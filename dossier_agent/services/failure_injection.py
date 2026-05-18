from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

from dossier_agent.models import FailureInjectionReport, FailureInjectionResult


def _load_chaos_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "run_resilience_chaos.py"
    spec = importlib.util.spec_from_file_location("dossier_resilience_chaos", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load chaos script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_failure_injection_demo(limit: int = 0) -> FailureInjectionReport:
    started = perf_counter()
    chaos = _load_chaos_module()
    profiles = chaos.CHAOS_PROFILES[:limit] if limit else chaos.CHAOS_PROFILES
    results: list[FailureInjectionResult] = []
    for profile in profiles:
        payload: dict[str, Any] = chaos._run_profile(profile)
        results.append(FailureInjectionResult.model_validate(payload))
    return FailureInjectionReport(
        total_profiles=len(results),
        passed_profiles=sum(1 for result in results if result.passed),
        elapsed_seconds=round(perf_counter() - started, 2),
        results=results,
    )
