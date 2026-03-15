import os
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["FLAGS_enable_pir_in_executor"] = "0"

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from paddleocr import PaddleOCR
from invoice_parser import parse_invoice_ocr, verify_invoice_math
import shutil
import uuid
import time

app = FastAPI(title="Invoice AI Scanner", version="1.0")

print("Loading OCR models...")
ocr = PaddleOCR(lang='en', device="cpu")
print("Models loaded. Server ready.")


@app.get("/health")
def health():
    return {"status": "ok", "message": "Invoice AI Scanner is running"}


@app.post("/scan")
async def scan_invoice(files: list[UploadFile] = File(...)):
    start_time = time.time()
    
    # Save uploaded files temporarily
    temp_paths = []
    for f in files:
        ext = f.filename.split(".")[-1] if "." in f.filename else "jpg"
        temp_path = f"temp_{uuid.uuid4().hex[:8]}.{ext}"
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(f.file, buffer)
        temp_paths.append(temp_path)
    
    # Run OCR on all pages
    all_text = []
    for page_file in temp_paths:
        result = ocr.predict(page_file)
        for res in result:
            if hasattr(res, 'rec_texts'):
                for text, score in zip(res.rec_texts, res.rec_scores):
                    all_text.append({"text": text, "confidence": round(score, 3)})
            elif isinstance(res, dict) and 'rec_texts' in res:
                for text, score in zip(res['rec_texts'], res['rec_scores']):
                    all_text.append({"text": text, "confidence": round(score, 3)})
    
    # Clean up temp files
    for p in temp_paths:
        try:
            os.remove(p)
        except Exception:
            pass
    
    # Parse invoice
    invoice = parse_invoice_ocr(all_text)
    
    # Run math verification
    checks = verify_invoice_math(invoice)
    passed = sum(1 for c in checks if c["pass"])
    
    elapsed = round(time.time() - start_time, 2)
    
    # Build response
    response = {
        "success": True,
        "processing_time_seconds": elapsed,
        "pages_scanned": len(temp_paths),
        "text_blocks_detected": len(all_text),
        "invoice": invoice,
        "verification": {
            "total_checks": len(checks),
            "passed": passed,
            "failed": len(checks) - passed,
            "all_passed": passed == len(checks),
            "details": checks,
        },
    }
    
    return JSONResponse(content=response)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)