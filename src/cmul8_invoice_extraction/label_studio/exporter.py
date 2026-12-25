
"""Export Label Studio annotations and preserve review results."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]

OUT = ROOT / "artifacts" / "label_studio" / "exports"
CHANGES = ROOT / "artifacts" / "label_studio" / "changes"


def get_headers(base_url: str, token: str, token_type: str) -> dict:
    """Generate authentication headers for Label Studio."""

    if token_type == "pat":
        response = requests.post(
            f"{base_url}/api/token/refresh",
            json={"refresh": token},
            timeout=30,
        )
        response.raise_for_status()

        access_token = response.json().get("access")

        if not access_token:
            raise RuntimeError(
                "PAT refresh did not return an access token."
            )

        return {
            "Authorization": f"Bearer {access_token}"
        }

    return {
        "Authorization": f"Token {token}"
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--url",
        default=os.getenv(
            "LABEL_STUDIO_URL",
            "http://localhost:8080",
        ),
    )

    parser.add_argument(
        "--project-id",
        type=int,
        required=True,
    )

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
        raise SystemExit(
            "Set LABEL_STUDIO_API_KEY environment variable."
        )

    base_url = args.url.rstrip("/")

    headers = get_headers(
        base_url,
        args.token,
        args.token_type,
    )

    # Fetch reviewed project annotations.
    response = requests.get(
        f"{base_url}/api/projects/{args.project_id}/export",
        headers=headers,
        params={"exportType": "JSON"},
        timeout=120,
    )

    response.raise_for_status()

    data = response.json()

    OUT.mkdir(parents=True, exist_ok=True)
    CHANGES.mkdir(parents=True, exist_ok=True)

    # Preserve the original export.
    export_path = OUT / "reviewed_export.json"

    export_path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )

    print(f"Exported {len(data)} tasks.")

    print(f"Saved export: {export_path}")

    # Preserve raw annotation results.
    changes = []

    for task in data:

        document_id = task.get(
            "data", {}
        ).get("document_id", "unknown")

        page = task.get(
            "data", {}
        ).get("page", 1)

        for annotation in task.get("annotations", []):

            for result in annotation.get("result", []):

                if result.get("from_name") not in {
                    "field",
                    "field_value",
                }:
                    continue

                value = result.get("value", {})

                field_labels = value.get(
                    "rectanglelabels", []
                )

                text_values = value.get("text", [])

                changes.append({
                    "change_id": (
                        f"task{task.get('id')}_"
                        f"ann{annotation.get('id')}_"
                        f"{result.get('id')}_"
                        f"{result.get('from_name')}"
                    ),

                    "task_id": task.get("id"),

                    "proposal_id": result.get("id"),

                    "document_id": document_id,

                    "field": (
                        field_labels[0]
                        if field_labels
                        else None
                    ),

                    "page": page,

                    "action": "reviewed_region",

                    "reviewer": annotation.get(
                        "completed_by"
                    ),

                    "timestamp": (
                        annotation.get("created_at")
                        or annotation.get("updated_at")
                    ),

                    "before_value": None,

                    "after_value": (
                        text_values[0]
                        if text_values
                        else None
                    ),

                    "before_box": None,

                    "after_box": (
                        [
                            value.get("x"),
                            value.get("y"),
                            value.get("width"),
                            value.get("height"),
                        ]
                        if "x" in value
                        else None
                    ),

                    "notes": (
                        "Raw reviewed annotation result. "
                        "Before/after classification "
                        "requires comparison with original proposals."
                    ),
                })

    changes_path = CHANGES / "review_changes.jsonl"

    with changes_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for record in changes:

            file.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )

    print(
        f"Wrote {len(changes)} annotation records "
        f"to {changes_path}"
    )


if __name__ == "__main__":
    main()
