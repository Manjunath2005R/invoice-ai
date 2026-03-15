import os
from dotenv import load_dotenv
from supabase import create_client
from difflib import SequenceMatcher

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
    text = text.lower().strip()
    text = text.replace("（", "(").replace("）", ")")
    # Remove extra spaces
    text = " ".join(text.split())
    # Common OCR fixes
    replacements = {
        "ssplate": "ss plate",
        "msplate": "ms plate",
        "mmss": "mm ss",
        "mmms": "mm ms",
        "outter": "outer",
        "mirrorplate": "mirror plate",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def match_item(invoice_desc, invoice_hsn, quoted_items):
    inv_normalized = normalize_description(invoice_desc)

    best_match = None
    best_score = 0

    for qi in quoted_items:
        score = 0

        # Method 1: HSN code match + name similarity
        qi_normalized = normalize_description(qi["item_description"])

        # Name similarity
        name_score = SequenceMatcher(None, inv_normalized, qi_normalized).ratio()

        # HSN bonus
        hsn_bonus = 0.15 if (invoice_hsn and qi.get("hsn_code") and invoice_hsn == qi["hsn_code"]) else 0

        score = name_score + hsn_bonus

        if score > best_score:
            best_score = score
            best_match = qi

    # Return match with confidence
    if best_match and best_score >= 0.55:
        return best_match, round(best_score, 3)

    return None, 0


def compare_invoice_to_quotation(invoice_data):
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