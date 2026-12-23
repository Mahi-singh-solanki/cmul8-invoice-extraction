
import argparse
import csv
import json
import random
from pathlib import Path


def split_dataset(
    annotation_dir,
    output_dir,
    train_size=200,
    test_size=150,
    seed=42
):
    annotation_dir = Path(annotation_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect annotation files
    annotation_files = sorted(annotation_dir.glob("*.json"))

    document_ids = [path.stem for path in annotation_files]

    # Check duplicate document IDs
    if len(document_ids) != len(set(document_ids)):
        raise ValueError("Duplicate document IDs found.")

    total_documents = len(document_ids)

    # Validate split sizes
    if train_size + test_size != total_documents:
        raise ValueError(
            f"Expected {train_size + test_size} documents, "
            f"but found {total_documents}."
        )

    # Reproducible shuffle
    rng = random.Random(seed)
    rng.shuffle(document_ids)

    # Split
    train_ids = document_ids[:train_size]
    test_ids = document_ids[train_size:]

    # Create manifest
    manifest = {
        "project": "CMUL8 Invoice Understanding and Extraction",
        "seed": seed,
        "total_documents": total_documents,
        "train_count": len(train_ids),
        "test_count": len(test_ids),
        "train_document_ids": train_ids,
        "test_document_ids": test_ids
    }

    # Save JSON manifest
    json_path = output_dir / "assignment_split.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    # Save CSV manifest
    csv_path = output_dir / "assignment_split.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["document_id", "split"])

        for doc_id in train_ids:
            writer.writerow([doc_id, "train"])

        for doc_id in test_ids:
            writer.writerow([doc_id, "test"])

    # Final validation
    assert len(train_ids) == 200
    assert len(test_ids) == 150
    assert set(train_ids).isdisjoint(set(test_ids))
    assert len(set(train_ids) | set(test_ids)) == total_documents

    print("\n========== DATASET SPLIT ==========")
    print(f"Total documents : {total_documents}")
    print(f"Training        : {len(train_ids)}")
    print(f"Testing         : {len(test_ids)}")
    print(f"Random seed     : {seed}")
    print(f"Overlap         : {len(set(train_ids) & set(test_ids))}")

    print("\nSaved files:")
    print(json_path)
    print(csv_path)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Create the assignment 200/150 dataset split"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Directory containing annotation JSON files"
    )

    parser.add_argument(
        "--output",
        default="data/splits",
        help="Output directory for split manifests"
    )

    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    split_dataset(
        annotation_dir=args.input,
        output_dir=args.output,
        seed=args.seed
    )
