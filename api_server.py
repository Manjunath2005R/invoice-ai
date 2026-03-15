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

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from quotation_api import router as quotation_router
app.include_router(quotation_router)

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
            try:
                texts = res['rec_texts']
                scores = res['rec_scores']
                for text, score in zip(texts, scores):
                    all_text.append({"text": text, "confidence": round(score, 3)})
            except (KeyError, TypeError):
                pass
    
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

@app.post("/scan-and-compare")
async def scan_and_compare(files: list[UploadFile] = File(...)):
    """Scan invoice AND compare against saved quotation prices."""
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
            try:
                texts = res['rec_texts']
                scores = res['rec_scores']
                for text, score in zip(texts, scores):
                    all_text.append({"text": text, "confidence": round(score, 3)})
            except (KeyError, TypeError):
                pass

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

    # Run comparison against quotation database
    from comparator import compare_invoice_to_quotation
    comparison_report = compare_invoice_to_quotation(invoice)

    elapsed = round(time.time() - start_time, 2)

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
        "comparison": comparison_report,
    }

    return JSONResponse(content=response)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)