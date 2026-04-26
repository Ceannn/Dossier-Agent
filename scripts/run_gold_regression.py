from __future__ import annotations

import json

from dossier_agent.services.gold import run_gold_regression


def main() -> None:
    result = run_gold_regression()
    print(
        f"Gold regression finished: {result.passed_tasks}/{result.total_tasks} tasks passed "
        f"(llm_mode={result.llm_mode})."
    )
    print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
