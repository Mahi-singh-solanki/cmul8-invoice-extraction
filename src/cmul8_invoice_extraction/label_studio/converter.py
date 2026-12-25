"""Convert CMUL8 grounded proposals into Label Studio tasks and predictions.

Run from project root:
  uv run python -m cmul8_invoice_extraction.label_studio.converter

The converter renders source PDFs to page PNGs using PyMuPDF and configures
Label Studio local-files serving. It also supports existing PNG/JPG page images.
"""

from __future__ import annotations
import argparse, json, re
from pathlib import Path
from collections import defaultdict
import fitz

ROOT = Path(__file__).resolve().parents[3]
PROPOSALS = ROOT / "artifacts/development/proposals.jsonl"
INVOICE_DIR = ROOT / "data/raw/invoices"
IMAGE_DIR = ROOT / "artifacts/label_studio/images"
IMPORT_DIR = ROOT / "artifacts/label_studio/imports"
CONFIG = ROOT / "configs/label_studio_config.xml"
FIELDS = {
    "invoice_number", "purchase_order_number", "invoice_date", "due_date",
    "amount_due", "total_amount", "total_tax"
}

def read_jsonl(path: Path):
    rows=[]
    with path.open(encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try: rows.append(json.loads(line))
                except json.JSONDecodeError as e: raise ValueError(f"{path}:{n}: {e}") from e
    return rows

def find_source(doc_id: str, invoice_dir: Path) -> Path:
    matches=[]
    for p in invoice_dir.rglob("*"):
        if p.is_file() and p.stem.lower() == doc_id.lower() and p.suffix.lower() in {".pdf",".png",".jpg",".jpeg",".tif",".tiff"}:
            matches.append(p)
    if len(matches) != 1:
        raise FileNotFoundError(f"{doc_id}: expected one matching PDF/image in {invoice_dir}, found {len(matches)}")
    return matches[0]

def render_page(source: Path, page_number: int, image_dir: Path) -> tuple[Path,int,int]:
    image_dir.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() == ".pdf":
        with fitz.open(source) as doc:
            if page_number < 1 or page_number > len(doc):
                raise ValueError(f"{source.name}: page {page_number} outside 1..{len(doc)}")
            page=doc[page_number-1]
            pix=page.get_pixmap(matrix=fitz.Matrix(200/72,200/72), alpha=False)
            target=image_dir/f"{source.stem}_page_{page_number:03d}.png"
            pix.save(target)
            return target, pix.width, pix.height
    if page_number != 1:
        raise ValueError(f"Image source {source.name} only supports page 1")
    target=image_dir/source.name
    if source.resolve() != target.resolve():
        target.write_bytes(source.read_bytes())
    from PIL import Image
    with Image.open(target) as im:
        return target, im.width, im.height

def make_result(proposal, width, height):
    x1,y1,x2,y2=[float(x) for x in proposal["box"]]
    x=x1/width*100; y=y1/height*100
    w=(x2-x1)/width*100; h=(y2-y1)/height*100
    region_id = re.sub(r"[^A-Za-z0-9_-]", "_", proposal["proposal_id"])[:64]
    return [
      {"id":region_id,"from_name":"field","to_name":"image","type":"rectanglelabels",
       "original_width":width,"original_height":height,"image_rotation":0,
       "value":{"x":x,"y":y,"width":w,"height":h,"rotation":0,"rectanglelabels":[proposal["field"]]}},
      {"id":region_id,"from_name":"field_value","to_name":"image","type":"textarea",
       "value":{"text":[str(proposal["value"])],"x":x,"y":y,"width":w,"height":h,"rotation":0}}
    ]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--proposals",type=Path,default=PROPOSALS)
    ap.add_argument("--invoice-dir",type=Path,default=INVOICE_DIR)
    ap.add_argument("--image-dir",type=Path,default=IMAGE_DIR)
    ap.add_argument("--output-dir",type=Path,default=IMPORT_DIR)
    args=ap.parse_args()
    proposals=read_jsonl(args.proposals)
    grouped=defaultdict(list)
    for p in proposals:
        if p.get("field") not in FIELDS: raise ValueError(f"Unknown field: {p.get('field')}")
        grouped[(p["document_id"],int(p["page"]))].append(p)

    tasks=[]
    for (doc_id,page_no), items in sorted(grouped.items()):
        source=find_source(doc_id,args.invoice_dir)
        image,width,height=render_page(source,page_no,args.image_dir)
        for p in items:
            if int(p["page_width"]) != width or int(p["page_height"]) != height:
                # A coordinate mismatch can happen if OCR and render DPI differ.
                # Do not silently scale: require explicit review of source dimensions.
                raise ValueError(
                    f"{doc_id} page {page_no}: proposal dimensions "
                    f"{p['page_width']}x{p['page_height']} != rendered {width}x{height}. "
                    "Render the page at the OCR source DPI or implement an explicit scale conversion."
                )
        results=[]
        for p in items: results.extend(make_result(p,width,height))
        # local-files URL is relative to LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT.
        # Generate path relative to the Label Studio document root (project root)
        rel = image.resolve().relative_to(ROOT.resolve())

        image_url = f"/data/local-files/?d={rel.as_posix()}"
        tasks.append({
            "data":{"image":image_url,"document_id":doc_id,"page":page_no},
            "predictions":[{"model_version":"cmul8-rule-based-v1","score":0.0,"result":results}]
        })
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/"tasks_with_predictions.json").write_text(json.dumps(tasks,indent=2),encoding="utf-8")
    (args.output_dir/"tasks.json").write_text(json.dumps([{"data":t["data"]} for t in tasks],indent=2),encoding="utf-8")
    (args.output_dir/"predictions.json").write_text(json.dumps([t["predictions"][0] for t in tasks],indent=2),encoding="utf-8")
    print(f"Created {len(tasks)} page tasks from {len(proposals)} proposals.")
    print(f"Rendered page images: {args.image_dir}")
    print(f"Import file: {args.output_dir/'tasks_with_predictions.json'}")

if __name__=="__main__": main()
