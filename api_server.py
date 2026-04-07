import os
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["FLAGS_enable_pir_in_executor"] = "0"

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from paddleocr import PaddleOCR
from invoice_parser import parse_invoice_ocr, verify_invoice_math
from image_preprocessor import preprocess_file, SUPPORTED_EXTENSIONS
import shutil
import uuid
import time

app = FastAPI(title="Invoice AI Scanner", version="2.0")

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


def get_file_extension(filename):
    if "." in filename:
        return filename.rsplit(".", 1)[-1].lower()
    return ""


def extract_ocr_data(ocr, file_path, y_offset=0.0):
    """Run OCR on a file and extract text + bounding boxes."""
    all_text = []
    page_height = 0

    try:
        result = ocr.predict(file_path)
        for res in result:
            try:
                texts = res.get('rec_texts', [])
                scores = res.get('rec_scores', [])
                polys = res.get('dt_polys', [None] * len(texts))

                for idx in range(len(texts)):
                    text = texts[idx] if idx < len(texts) else ""
                    score = scores[idx] if idx < len(scores) else 0
                    poly = polys[idx] if idx < len(polys) else None

                    block = {
                        "text": str(text),
                        "confidence": round(float(score), 3),
                    }

                    if poly is not None:
                        try:
                            # poly is a list of 4 points: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                            if hasattr(poly, 'tolist'):
                                poly = poly.tolist()
                            xs = [p[0] for p in poly]
                            ys = [p[1] for p in poly]
                            x_min = float(min(xs))
                            y_min = float(min(ys))
                            x_max = float(max(xs))
                            y_max = float(max(ys))
                            block["bbox"] = {
                                "x": x_min,
                                "y": y_min + y_offset,
                                "width": x_max - x_min,
                                "height": y_max - y_min,
                            }
                            page_height = max(page_height, y_max)
                        except Exception:
                            pass

                    all_text.append(block)
            except (KeyError, TypeError, AttributeError):
                pass
    except Exception as e:
        print(f"[OCR] Error processing {file_path}: {e}")

    return all_text, page_height


@app.get("/health")
def health():
    return {
        "status": "ok",
        "message": "Invoice AI Scanner v2.0 - Universal Format Support",
        "supported_formats": list(SUPPORTED_EXTENSIONS),
    }


@app.post("/scan")
async def scan_invoice(files: list[UploadFile] = File(...)):
    start_time = time.time()
    temp_paths = []
    processed_paths = []

    try:
        # Validate and save uploaded files
        for f in files:
            ext = get_file_extension(f.filename)
            if ext and ext not in SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file format '.{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
                )
            if not ext:
                ext = "jpg"
            temp_path = f"temp_{uuid.uuid4().hex[:8]}.{ext}"
            with open(temp_path, "wb") as buffer:
                shutil.copyfileobj(f.file, buffer)
            temp_paths.append(temp_path)

        # Preprocess files (PDF conversion, image enhancement)
        for temp_path in temp_paths:
            try:
                result_paths = preprocess_file(temp_path)
                if result_paths:
                    processed_paths.extend(result_paths)
                else:
                    processed_paths.append(temp_path)
            except Exception:
                processed_paths.append(temp_path)

        # Run OCR on all pages with y-offset for multi-page continuity
        all_text = []
        y_offset = 0.0
        pages_scanned = 0
        for page_file in processed_paths:
            page_text, page_height = extract_ocr_data(ocr, page_file, y_offset)
            all_text.extend(page_text)
            y_offset += page_height + 50  # Gap between pages
            pages_scanned += 1

        # Parse invoice
        invoice = parse_invoice_ocr(all_text)

        # Run math verification
        checks = verify_invoice_math(invoice)
        passed = sum(1 for c in checks if c["pass"])

        elapsed = round(time.time() - start_time, 2)

        response = {
            "success": True,
            "processing_time_seconds": elapsed,
            "pages_scanned": pages_scanned,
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

    except HTTPException:
        raise
    except Exception as e:
        elapsed = round(time.time() - start_time, 2)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e),
                "error_type": type(e).__name__,
                "processing_time_seconds": elapsed,
            }
        )
    finally:
        # Clean up ALL temp files
        for p in temp_paths + processed_paths:
            try:
                if os.path.exists(p) and p.startswith("temp_"):
                    os.remove(p)
            except Exception:
                pass


@app.post("/scan-and-compare")
async def scan_and_compare(files: list[UploadFile] = File(...)):
    """Scan invoice AND compare against saved quotation prices."""
    start_time = time.time()
    temp_paths = []
    processed_paths = []

    try:
        # Validate and save uploaded files
        for f in files:
            ext = get_file_extension(f.filename)
            if ext and ext not in SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file format '.{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
                )
            if not ext:
                ext = "jpg"
            temp_path = f"temp_{uuid.uuid4().hex[:8]}.{ext}"
            with open(temp_path, "wb") as buffer:
                shutil.copyfileobj(f.file, buffer)
            temp_paths.append(temp_path)

        # Preprocess files
        for temp_path in temp_paths:
            try:
                result_paths = preprocess_file(temp_path)
                if result_paths:
                    processed_paths.extend(result_paths)
                else:
                    processed_paths.append(temp_path)
            except Exception:
                processed_paths.append(temp_path)

        # Run OCR on all pages
        all_text = []
        y_offset = 0.0
        pages_scanned = 0
        for page_file in processed_paths:
            page_text, page_height = extract_ocr_data(ocr, page_file, y_offset)
            all_text.extend(page_text)
            y_offset += page_height + 50
            pages_scanned += 1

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
            "pages_scanned": pages_scanned,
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

    except HTTPException:
        raise
    except Exception as e:
        elapsed = round(time.time() - start_time, 2)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e),
                "error_type": type(e).__name__,
                "processing_time_seconds": elapsed,
            }
        )
    finally:
        for p in temp_paths + processed_paths:
            try:
                if os.path.exists(p) and p.startswith("temp_"):
                    os.remove(p)
            except Exception:
                pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
