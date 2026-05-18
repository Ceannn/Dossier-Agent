from __future__ import annotations

import argparse

from dossier_agent.api import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run queued dossier jobs.")
    parser.add_argument("--concurrency", type=int, default=0)
    args = parser.parse_args()
    app = create_app()
    if args.concurrency > 0:
        app.state.worker.concurrency = args.concurrency
    print(f"Run worker started. Polling for queued jobs. concurrency={app.state.worker.concurrency}")
    app.state.worker.poll_forever()


if __name__ == "__main__":
    main()
