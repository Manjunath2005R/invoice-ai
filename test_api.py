import requests

url = "http://localhost:8000/scan"

files = [
    ("files", ("page1.jpg", open("invoice_page1.jpg", "rb"), "image/jpeg")),
    ("files", ("page2.jpg", open("invoice_page2.jpg", "rb"), "image/jpeg")),
]

print("Uploading invoice pages to API...")
print("This will take 15-30 seconds...\n")

response = requests.post(url, files=files)
data = response.json()

print(f"Status: {data['success']}")
print(f"Processing time: {data['processing_time_seconds']} seconds")
print(f"Pages scanned: {data['pages_scanned']}")
print(f"Text blocks: {data['text_blocks_detected']}")
print(f"Line items found: {len(data['invoice']['line_items'])}")

print(f"\nSupplier: {data['invoice']['supplier'].get('name', '?')}")
print(f"GSTIN: {data['invoice']['supplier'].get('gstin', '?')}")
print(f"Invoice: {data['invoice']['invoice_details'].get('invoice_number', '?')}")
print(f"Grand Total: {data['invoice']['totals'].get('grand_total', '?')}")

v = data["verification"]
print(f"\nMath verification: {v['passed']}/{v['total_checks']} passed")
print(f"All passed: {v['all_passed']}")

if not v["all_passed"]:
    for c in v["details"]:
        if not c["pass"]:
            print(f"  FAILED: {c['check']}")

print("\nDone!")