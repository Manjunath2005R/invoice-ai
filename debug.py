import json

with open("scan_result_page1.json", "r", encoding="utf-8") as f:
    data = json.load(f)

for i, item in enumerate(data):
    if item["text"] == "721990":
        print(f"Found HSN at index {i}")
        for j in range(max(0, i-3), min(len(data), i+8)):
            t = data[j]["text"]
            c = data[j]["confidence"]
            print(f"  [{j}] [{c:.3f}] {t}")
        print()
        break