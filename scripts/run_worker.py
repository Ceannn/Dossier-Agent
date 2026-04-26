from __future__ import annotations

from dossier_agent.api import create_app


def main() -> None:
    app = create_app()
    print("Run worker started. Polling for queued jobs.")
    app.state.worker.poll_forever()


if __name__ == "__main__":
    main()
