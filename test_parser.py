import os
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["FLAGS_enable_pir_in_executor"] = "0"

from paddleocr import PaddleOCR
from invoice_parser import parse_invoice_ocr, verify_invoice_math
import json

print("Loading AI models...")
ocr = PaddleOCR(lang='en', device="cpu")

# Scan both pages
all_text = []
for page_file in ["invoice_page1.jpg", "invoice_page2.jpg"]:
    print(f"Scanning {page_file}...")
    result = ocr.predict(page_file)
    for res in result:
        if hasattr(res, 'rec_texts'):
            for text, score in zip(res.rec_texts, res.rec_scores):
                all_text.append({"text": text, "confidence": round(score, 3)})
        elif isinstance(res, dict) and 'rec_texts' in res:
            for text, score in zip(res['rec_texts'], res['rec_scores']):
                all_text.append({"text": text, "confidence": round(score, 3)})

print(f"\nTotal text blocks from both pages: {len(all_text)}")

# Parse into structured data
print("\n--- PARSING INVOICE ---")
invoice = parse_invoice_ocr(all_text)

# Display results
print("\n=== SUPPLIER ===")
for k, v in invoice["supplier"].items():
    print(f"  {k}: {v}")

print("\n=== BUYER ===")
for k, v in invoice["buyer"].items():
    print(f"  {k}: {v}")

print("\n=== INVOICE DETAILS ===")
for k, v in invoice["invoice_details"].items():
    print(f"  {k}: {v}")

print(f"\n=== LINE ITEMS ({len(invoice['line_items'])} found) ===")
for i, item in enumerate(invoice["line_items"]):
    desc = item.get("description", "?")[:40]
    qty = item.get("quantity", "?")
    rate = item.get("rate", "?")
    amt = item.get("amount", "?")
    match = "OK" if item.get("amount_match") else "MISMATCH"
    print(f"  {i+1:2d}. {desc:<40s} | Qty: {str(qty):>8s} | Rate: {str(rate):>10s} | Amt: {str(amt):>12s} | {match}")

print("\n=== TAX SUMMARY ===")
for k, v in invoice["tax_summary"].items():
    print(f"  {k}: {v}")

print("\n=== TOTALS ===")
for k, v in invoice["totals"].items():
    print(f"  {k}: {v}")

# Run math verification
print("\n=== MATH VERIFICATION ===")
checks = verify_invoice_math(invoice)
passed = sum(1 for c in checks if c["pass"])
print(f"  {passed}/{len(checks)} checks passed")
for c in checks:
    status = "PASS" if c["pass"] else "FAIL"
    print(f"  [{status}] {c['check']}")

# Save everything
with open("parsed_invoice.json", "w", encoding="utf-8") as f:
    json.dump(invoice, f, indent=2, ensure_ascii=False)
print("\nFull parsed data saved to parsed_invoice.json")
