import os
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["FLAGS_enable_pir_in_executor"] = "0"

from paddleocr import PaddleOCR
import json

print("Loading AI models...")
ocr = PaddleOCR(lang='en', device="cpu")

print("\n--- Scanning invoice page 1 ---")
result = ocr.predict("invoice_page1.jpg")

all_text = []
for res in result:
    if hasattr(res, 'rec_texts'):
        texts = res.rec_texts
        scores = res.rec_scores
        for text, score in zip(texts, scores):
            all_text.append({
                'text': text,
                'confidence': round(score, 3)
            })
    elif isinstance(res, dict) and 'rec_texts' in res:
        texts = res['rec_texts']
        scores = res['rec_scores']
        for text, score in zip(texts, scores):
            all_text.append({
                'text': text,
                'confidence': round(score, 3)
            })

print(f"\nTotal text blocks detected: {len(all_text)}")
print("=" * 60)
for item in all_text:
    conf = item['confidence']
    marker = "  " if conf > 0.85 else "!!"
    print(f"{marker} [{conf:.3f}] {item['text']}")

with open("scan_result_page1.json", "w", encoding="utf-8") as f:
    json.dump(all_text, f, indent=2, ensure_ascii=False)

print("\n" + "=" * 60)
print("Results saved to scan_result_page1.json")
print("Done!")
