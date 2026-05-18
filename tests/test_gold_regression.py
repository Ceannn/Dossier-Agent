from dossier_agent.api import create_app
from dossier_agent.config import Settings
from dossier_agent.repository import InMemoryRunRepository
from dossier_agent.services.gold import load_gold_tasks, run_gold_regression
from dossier_agent.workflow import WorkflowService

from tests.api_harness import ApiHarness
from tests.fakes import FakeLLMClient


def build_client() -> ApiHarness:
    workflow = WorkflowService(repo=InMemoryRunRepository(), llm=FakeLLMClient())
    app = create_app(settings=Settings(openai_api_key="test-key", openai_response_cache_backend="off"), workflow=workflow)
    return ApiHarness(app)


def test_load_gold_tasks_discovers_fixture_set() -> None:
    tasks = load_gold_tasks()

    assert len(tasks) >= 3
    assert tasks[0].task_id.startswith("task_")


def test_run_gold_regression_passes_fixture_suite() -> None:
    result = run_gold_regression()

    assert result.total_tasks >= 3
    assert result.passed_tasks == result.total_tasks
    assert all(task_result.all_passed for task_result in result.results)


def test_gold_regression_api_endpoint_returns_summary() -> None:
    client = build_client()

    response = client.post("/api/evals/gold/regression")

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_tasks"] >= 3
    assert payload["passed_tasks"] == payload["total_tasks"]
