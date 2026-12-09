"""
PROJECT 03 - Invoice processing (structured extraction + validation + human review)

The pattern from the video, and the #1 rule of production AI:
    THE LLM READS.  CODE CHECKS.  A HUMAN DECIDES WHEN UNSURE.

    invoice (messy text) -> LLM extracts JSON -> Python validates (subtotal + tax = total, etc.)
                                                   |-- all checks pass  -> approved.csv
                                                   |-- anything fails   -> review_queue.csv (with reasons)

Run:
    python process.py                    # processes every file in ./invoices
    python process.py invoices/inv_002_brightlights.txt

PDFs: `pip install pypdf` and drop .pdf files in ./invoices; their text is extracted first.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.llm import chat_json, info  # noqa: E402

HERE = Path(__file__).parent
TOLERANCE = 0.02           # allow 2 cents of rounding
REQUIRED = ["vendor", "invoice_number", "invoice_date", "subtotal", "total"]

SYSTEM = """You extract data from invoices. Copy numbers exactly as printed; do NOT fix math errors.
Use null for anything that is missing or unclear. Never invent an invoice number or date.
Dates as YYYY-MM-DD when the full date is printed, otherwise null.
Return JSON with this shape:
{"vendor": str, "invoice_number": str|null, "invoice_date": str|null,
 "line_items": [{"description": str, "quantity": number, "unit_price": number, "amount": number}],
 "subtotal": number|null, "tax": number|null, "total": number|null,
 "confidence": number between 0 and 1 (how sure you are the extraction is right)}"""


def read_text(path: Path):
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def extract(text):
    return chat_json(f"Invoice:\n\n{text}", SYSTEM)


def num(x):
    try:
        return float(str(x).replace(",", "").replace("$", ""))
    except (TypeError, ValueError):
        return None


def validate(inv):
    """Deterministic checks. These never hallucinate."""
    problems = []
    for field in REQUIRED:
        if inv.get(field) in (None, "", []):
            problems.append(f"missing {field}")

    items = inv.get("line_items") or []
    for it in items:
        q, p, a = num(it.get("quantity")), num(it.get("unit_price")), num(it.get("amount"))
        if None not in (q, p, a) and abs(q * p - a) > TOLERANCE:
            problems.append(f"line '{it.get('description')}': {q} x {p} != {a}")

    sub, tax, tot = num(inv.get("subtotal")), num(inv.get("tax")) or 0.0, num(inv.get("total"))
    if items and sub is not None:
        s = sum(num(it.get("amount")) or 0 for it in items)
        if abs(s - sub) > TOLERANCE:
            problems.append(f"line items add to {s:.2f} but subtotal says {sub:.2f}")
    if sub is not None and tot is not None and abs(sub + tax - tot) > TOLERANCE:
        problems.append(f"subtotal + tax = {sub + tax:.2f} but total says {tot:.2f}")

    conf = num(inv.get("confidence"))
    if conf is not None and conf < 0.8:
        problems.append(f"low model confidence ({conf})")
    return problems


def main(paths):
    print(f"Invoice processor ({info()})\n")
    approved, review = [], []
    for path in paths:
        print(f"-> {path.name}")
        try:
            inv = extract(read_text(path))
            problems = validate(inv)
        except Exception as e:                       # bad JSON etc. -> a human looks at it
            inv, problems = {}, [f"extraction failed: {e}"]
        row = {"file": path.name, "vendor": inv.get("vendor"), "invoice_number": inv.get("invoice_number"),
               "invoice_date": inv.get("invoice_date"), "subtotal": inv.get("subtotal"),
               "tax": inv.get("tax"), "total": inv.get("total")}
        if problems:
            row["reasons"] = "; ".join(problems)
            review.append(row)
            print("   REVIEW:", row["reasons"])
        else:
            approved.append(row)
            print(f"   OK  {row['vendor']}  total {row['total']}")
        (HERE / "extracted").mkdir(exist_ok=True)
        (HERE / "extracted" / f"{path.stem}.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")

    for name, rows in [("approved.csv", approved), ("review_queue.csv", review)]:
        if rows:
            with open(HERE / name, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    print(f"\n{len(approved)} approved, {len(review)} sent to human review.")


if __name__ == "__main__":
    args = [Path(a) for a in sys.argv[1:]]
    files = args or sorted(p for p in (HERE / "invoices").iterdir() if p.suffix.lower() in {".txt", ".pdf"})
    main(files)
