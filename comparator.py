import os
import re
from dotenv import load_dotenv
from supabase import create_client
from rapidfuzz import fuzz

load_dotenv()

supabase = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)


def find_supplier_by_gstin(gstin):
    result = supabase.table("suppliers").select("*").eq("gstin", gstin).execute()
    if result.data:
        return result.data[0]
    return None


def get_active_quotation(supplier_id):
    result = (
        supabase.table("quotations")
        .select("*")
        .eq("supplier_id", supplier_id)
        .eq("status", "active")
        .order("created_at", desc=True)
        .limit(1)
        .execute()
    )
    if result.data:
        return result.data[0]
    return None


def get_quotation_items(quotation_id):
    result = (
        supabase.table("quotation_items")
        .select("*")
        .eq("quotation_id", quotation_id)
        .execute()
    )
    return result.data or []


def normalize_description(text):
    """Normalize item description for matching."""
    text = text.lower().strip()
    text = text.replace("\uff08", "(").replace("\uff09", ")")
    text = " ".join(text.split())
    # OCR error corrections
    replacements = {
        "ssplate": "ss plate",
        "msplate": "ms plate",
        "mmss": "mm ss",
        "mmms": "mm ms",
        "outter": "outer",
        "mirrorplate": "mirror plate",
        "ss202": "ss 202",
        "ss304": "ss 304",
        "ss316": "ss 316",
        "ss409": "ss 409",
        "contaner": "container",
        "containar": "container",
        "plat ": "plate ",
        "seet": "sheet",
        "sheat": "sheet",
        "pipee": "pipe",
        "anglee": "angle",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def extract_material_keywords(text):
    """Extract domain-specific keywords from item description for matching."""
    text = normalize_description(text)
    keywords = set()

    # Thickness (e.g., "1.2mm", "0.8 mm")
    for m in re.finditer(r'(\d+\.?\d*)\s*mm', text):
        keywords.add(f"{m.group(1)}mm")

    # Material type
    if "ss " in text or " ss" in text or text.startswith("ss"):
        keywords.add("ss")
    if "ms " in text or " ms" in text or text.startswith("ms"):
        keywords.add("ms")
    if "gi " in text or " gi" in text:
        keywords.add("gi")
    if "aluminium" in text or "aluminum" in text:
        keywords.add("aluminium")
    if "copper" in text:
        keywords.add("copper")
    if "brass" in text:
        keywords.add("brass")

    # Grade (3-digit numbers that are common grades)
    known_grades = {"200", "201", "202", "204", "301", "302", "304", "316",
                    "321", "347", "409", "410", "420", "430", "440"}
    for m in re.finditer(r'\b(\d{3})\b', text):
        if m.group(1) in known_grades:
            keywords.add(f"grade{m.group(1)}")

    # Form/shape
    forms = {"plate", "sheet", "pipe", "tube", "rod", "bar", "angle", "channel",
             "coil", "strip", "wire", "flange", "elbow", "tee", "reducer",
             "container", "tank", "vessel"}
    for form in forms:
        if form in text:
            keywords.add(form)

    # Finish
    finishes = {"mirror", "matte", "matt", "brushed", "polished", "hairline",
                "satin", "2b", "ba", "no.4", "no.8"}
    for finish in finishes:
        if finish in text:
            keywords.add(f"finish_{finish}")

    # Part identifiers in parentheses
    for m in re.finditer(r'\(([^)]+)\)', text):
        keywords.add(f"part_{m.group(1).strip()}")

    return keywords


def match_item(invoice_desc, invoice_hsn, quoted_items):
    """Match invoice item to quotation item using multi-strategy fuzzy matching."""
    inv_normalized = normalize_description(invoice_desc)
    inv_keywords = extract_material_keywords(invoice_desc)
    inv_tokens = set(inv_normalized.split())

    best_match = None
    best_score = 0

    for qi in quoted_items:
        qi_normalized = normalize_description(qi["item_description"])
        qi_keywords = extract_material_keywords(qi["item_description"])
        qi_tokens = set(qi_normalized.split())

        # Strategy 1: Full string fuzzy ratio (30% weight)
        full_ratio = fuzz.ratio(inv_normalized, qi_normalized) / 100.0

        # Strategy 2: Token overlap / Jaccard similarity (25% weight)
        if inv_tokens and qi_tokens:
            intersection = inv_tokens & qi_tokens
            union = inv_tokens | qi_tokens
            token_score = len(intersection) / len(union)
        else:
            token_score = 0

        # Strategy 3: Material keyword matching (25% weight)
        if inv_keywords and qi_keywords:
            kw_intersection = inv_keywords & qi_keywords
            kw_union = inv_keywords | qi_keywords
            keyword_score = len(kw_intersection) / len(kw_union)
        else:
            keyword_score = 0

        # Strategy 4: Partial ratio for substring matching (20% weight)
        partial_ratio = fuzz.partial_ratio(inv_normalized, qi_normalized) / 100.0

        # Weighted combination
        score = (full_ratio * 0.30 +
                 token_score * 0.25 +
                 keyword_score * 0.25 +
                 partial_ratio * 0.20)

        # HSN code bonus
        if invoice_hsn and qi.get("hsn_code") and invoice_hsn == qi["hsn_code"]:
            score += 0.15

        if score > best_score:
            best_score = score
            best_match = qi

    if best_match and best_score >= 0.45:
        return best_match, round(best_score, 3)

    return None, 0


def compare_invoice_to_quotation(invoice_data):
    """Compare invoice items against saved quotation prices."""
    report = {
        "supplier": invoice_data.get("supplier", {}),
        "invoice_details": invoice_data.get("invoice_details", {}),
        "totals": invoice_data.get("totals", {}),
        "comparison": [],
        "summary": {
            "total_items": 0,
            "matched": 0,
            "overcharged": 0,
            "undercharged": 0,
            "exact_match": 0,
            "not_found": 0,
            "total_overcharge_amount": 0,
            "total_undercharge_amount": 0,
        },
    }

    # Find supplier by GSTIN
    gstin = invoice_data.get("supplier", {}).get("gstin")
    if not gstin:
        report["error"] = "No supplier GSTIN found in invoice"
        return report

    supplier = find_supplier_by_gstin(gstin)
    if not supplier:
        report["error"] = f"Supplier with GSTIN {gstin} not found in database. Please add this supplier first."
        return report

    # Get active quotation
    quotation = get_active_quotation(supplier["id"])
    if not quotation:
        report["error"] = f"No active quotation found for {supplier['name']}. Please add a quotation first."
        return report

    # Get all quoted items
    quoted_items = get_quotation_items(quotation["id"])
    if not quoted_items:
        report["error"] = "Quotation has no line items."
        return report

    report["quotation_ref"] = quotation.get("quotation_ref", "N/A")
    report["quoted_items_count"] = len(quoted_items)

    # Compare each invoice item against quotation
    for inv_item in invoice_data.get("line_items", []):
        report["summary"]["total_items"] += 1

        inv_desc = inv_item.get("description", "")
        inv_hsn = inv_item.get("hsn_code", "")
        inv_qty = inv_item.get("quantity", 0) or 0
        inv_rate = inv_item.get("rate", 0) or 0
        inv_amount = inv_item.get("amount", 0) or 0

        # Find matching quotation item
        matched_qi, confidence = match_item(inv_desc, inv_hsn, quoted_items)

        if matched_qi:
            quoted_rate = float(matched_qi["quoted_rate"])
            rate_diff = round(inv_rate - quoted_rate, 2)
            amount_diff = round(rate_diff * inv_qty, 2)

            if abs(rate_diff) < 0.01:
                status = "exact"
                report["summary"]["exact_match"] += 1
                report["summary"]["matched"] += 1
            elif rate_diff > 0:
                status = "overcharged"
                report["summary"]["overcharged"] += 1
                report["summary"]["matched"] += 1
                report["summary"]["total_overcharge_amount"] += amount_diff
            else:
                status = "undercharged"
                report["summary"]["undercharged"] += 1
                report["summary"]["matched"] += 1
                report["summary"]["total_undercharge_amount"] += abs(amount_diff)

            comparison_item = {
                "invoice_description": inv_desc,
                "matched_quotation_item": matched_qi["item_description"],
                "match_confidence": confidence,
                "hsn_code": inv_hsn,
                "quantity": inv_qty,
                "invoice_rate": inv_rate,
                "quoted_rate": quoted_rate,
                "rate_difference": rate_diff,
                "amount_difference": amount_diff,
                "status": status,
            }
        else:
            status = "not_found"
            report["summary"]["not_found"] += 1
            comparison_item = {
                "invoice_description": inv_desc,
                "matched_quotation_item": None,
                "match_confidence": 0,
                "hsn_code": inv_hsn,
                "quantity": inv_qty,
                "invoice_rate": inv_rate,
                "quoted_rate": None,
                "rate_difference": None,
                "amount_difference": None,
                "status": status,
            }

        report["comparison"].append(comparison_item)

    # Round totals
    report["summary"]["total_overcharge_amount"] = round(report["summary"]["total_overcharge_amount"], 2)
    report["summary"]["total_undercharge_amount"] = round(report["summary"]["total_undercharge_amount"], 2)

    return report
