"""Validate Label Studio import/export artifacts and required evidence."""
from __future__ import annotations
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"artifacts/label_studio"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--require-screenshots",action="store_true")
    a=ap.parse_args()
    import_file=BASE/"imports/tasks_with_predictions.json"
    tasks=json.loads(import_file.read_text(encoding="utf-8"))
    assert tasks, "No Label Studio tasks found."
    task_ids=[t["data"]["document_id"]+"_"+str(t["data"]["page"]) for t in tasks]
    assert len(task_ids)==len(set(task_ids)), "Duplicate document/page tasks."
    for task in tasks:
        assert task.get("predictions"), f"Task missing predictions: {task['data']}"
        for result in task["predictions"][0]["result"]:
            assert result["from_name"] in {"field","field_value"}
    print(f"Import validation PASS: {len(tasks)} page tasks.")

    export=BASE/"exports/reviewed_export.json"
    if export.exists():
        reviewed=json.loads(export.read_text(encoding="utf-8"))
        print(f"Reviewed export found: {len(reviewed)} tasks.")
    else:
        print("Reviewed export not found yet (expected before human review).")

    if a.require_screenshots:
        required=["accepted.png","rejected.png","value_corrected.png","box_corrected.png","missing_field_added.png"]
        missing=[n for n in required if not (BASE/"screenshots"/n).exists()]
        if missing: raise SystemExit("Missing evidence screenshots: "+", ".join(missing))
        print("Five review-action screenshots: PASS")

if __name__=="__main__": main()
