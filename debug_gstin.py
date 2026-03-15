import os
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["FLAGS_enable_pir_in_executor"] = "0"

from paddleocr import PaddleOCR

ocr = PaddleOCR(lang='en', device="cpu")

result = ocr.predict("invoice_page1.jpg")

for idx, res in enumerate(result):
    print(f"Result {idx}: type={type(res).__name__}")
    
    # Try all possible ways to access data
    if hasattr(res, 'rec_texts'):
        print(f"  hasattr rec_texts: YES, count={len(res.rec_texts)}")
    if isinstance(res, dict) and 'rec_texts' in res:
        print(f"  dict rec_texts: YES, count={len(res['rec_texts'])}")
    if hasattr(res, '__dict__'):
        keys = [k for k in res.__dict__.keys() if not k.startswith('_')]
        print(f"  object keys: {keys[:10]}")
    if hasattr(res, 'keys'):
        print(f"  dict keys: {list(res.keys())[:10]}")
    
    # Try to get first 3 texts no matter what
    try:
        texts = res.rec_texts if hasattr(res, 'rec_texts') else res.get('rec_texts', [])
        for t in texts[:3]:
            print(f"  text: '{t}'")
    except:
        pass
    
    # Also try dict-style access
    try:
        texts = res['rec_texts']
        for t in texts[:3]:
            print(f"  dict-text: '{t}'")
    except:
        pass

    break