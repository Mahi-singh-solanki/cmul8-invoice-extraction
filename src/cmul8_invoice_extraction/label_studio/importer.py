
"""Import tasks into Label Studio using PAT or legacy token authentication."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]
TASKS = ROOT / "artifacts/label_studio/imports/tasks_with_predictions.json"


def get_headers(base_url: str, token: str, token_type: str) -> dict:
    if token_type == "pat":
        response = requests.post(
            f"{base_url}/api/token/refresh",
            json={"refresh": token},
            timeout=30,
        )
        response.raise_for_status()

        access_token = response.json().get("access")
        if not access_token:
            raise RuntimeError("PAT refresh did not return an access token.")

        return {"Authorization": f"Bearer {access_token}"}

    return {"Authorization": f"Token {token}"}


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default=os.getenv("LABEL_STUDIO_URL", "http://localhost:8080"),
    )
    parser.add_argument("--project-id", type=int, required=True)
    parser.add_argument("--tasks", type=Path, default=TASKS)
    parser.add_argument(
        "--token",
        default=os.getenv("LABEL_STUDIO_API_KEY"),
    )
    parser.add_argument(
        "--token-type",
        choices=["pat", "legacy"],
        default="pat",
    )

    args = parser.parse_args()

    if not args.token:
        raise SystemExit("Set LABEL_STUDIO_API_KEY first.")

    base_url = args.url.rstrip("/")
    headers = get_headers(base_url, args.token, args.token_type)

    tasks = json.loads(args.tasks.read_text(encoding="utf-8"))

    with args.tasks.open("rb") as file:
        response = requests.post(
            f"{base_url}/api/projects/{args.project_id}/import",
            headers=headers,
            files={
                "file": (
                    "tasks.json",
                    file,
                    "application/json",
                )
            },
            timeout=120,
        )

    response.raise_for_status()

    print("Import successful!")
    print(json.dumps(response.json(), indent=2))


if __name__ == "__main__":
    main()
