import os
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["FLAGS_enable_pir_in_executor"] = "0"

from paddleocr import PaddleOCR
from invoice_parser import parse_invoice_ocr, verify_invoice_math
from comparator import compare_invoice_to_quotation

print("Loading AI models...")
ocr = PaddleOCR(lang='en', device="cpu")

# Scan both pages
all_text = []
for page_file in ["invoice_page1.jpg", "invoice_page2.jpg"]:
    print(f"Scanning {page_file}...")
    result = ocr.predict(page_file)
    for res in result:
        try:
            texts = res['rec_texts']
            scores = res['rec_scores']
            for text, score in zip(texts, scores):
                all_text.append({"text": text, "confidence": round(score, 3)})
        except (KeyError, TypeError):
            pass

# Parse invoice
print("Parsing invoice data...")
invoice = parse_invoice_ocr(all_text)

# Compare against quotation database
print("Comparing against saved quotation prices...\n")
report = compare_invoice_to_quotation(invoice)

if report.get("error"):
    print(f"ERROR: {report['error']}")
else:
    # Print comparison results
    print("=" * 80)
    print(f"INVOICE COMPARISON REPORT")
    print(f"Supplier: {report['supplier'].get('name', '?')}")
    print(f"Invoice: {report['invoice_details'].get('invoice_number', '?')}")
    print(f"Quotation Ref: {report.get('quotation_ref', '?')}")
    print("=" * 80)

    for item in report["comparison"]:
        desc = item["invoice_description"][:38]
        status = item["status"].upper()

        if status == "EXACT":
            symbol = "OK"
            detail = f"Rate: {item['invoice_rate']}"
        elif status == "OVERCHARGED":
            symbol = "XX"
            detail = f"Billed: {item['invoice_rate']} | Quoted: {item['quoted_rate']} | OVERCHARGED by {item['rate_difference']}/unit = {item['amount_difference']} total"
        elif status == "UNDERCHARGED":
            symbol = "--"
            detail = f"Billed: {item['invoice_rate']} | Quoted: {item['quoted_rate']} | Under by {abs(item['rate_difference'])}/unit"
        else:
            symbol = "??"
            detail = "Not found in quotation"

        print(f"  [{symbol}] {desc:<38s} | {detail}")

    # Summary
    s = report["summary"]
    print("\n" + "=" * 80)
    print("SUMMARY")
    print(f"  Total items:        {s['total_items']}")
    print(f"  Exact match:        {s['exact_match']}")
    print(f"  Overcharged:        {s['overcharged']}")
    print(f"  Undercharged:       {s['undercharged']}")
    print(f"  Not found:          {s['not_found']}")
    print(f"  TOTAL OVERCHARGE:   Rs. {s['total_overcharge_amount']:,.2f}")
    print(f"  Total undercharge:  Rs. {s['total_undercharge_amount']:,.2f}")
    print("=" * 80)

print("\nDone!")