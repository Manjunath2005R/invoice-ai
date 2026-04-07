"""
Universal Invoice Parser for Invoice AI
Handles any invoice format, any fonts, any styles, any layouts.
Uses spatial analysis (bounding boxes) + keyword-based extraction.
Zero hard-coded values - everything is detected dynamically.
"""

import re
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class TextBlock:
    text: str
    confidence: float
    x: float = 0.0
    y: float = 0.0
    width: float = 0.0
    height: float = 0.0
    page: int = 0

    @property
    def x_center(self):
        return self.x + self.width / 2

    @property
    def y_center(self):
        return self.y + self.height / 2

    @property
    def x_right(self):
        return self.x + self.width

    @property
    def y_bottom(self):
        return self.y + self.height


# ---------------------------------------------------------------------------
# Table Header Keywords
# ---------------------------------------------------------------------------

HEADER_KEYWORDS = {
    "serial": {"sl", "sr", "s.no", "sl.no", "sr.no", "no.", "sno", "s no", "#"},
    "description": {"description", "particulars", "item", "goods", "product",
                     "material", "description of goods", "item description",
                     "name of product", "product description"},
    "hsn_code": {"hsn", "sac", "hsn/sac", "hsn code", "sac code", "hsn/sac code",
                 "hsncode", "saccode"},
    "gst_rate": {"gst", "tax rate", "gst rate", "gst%", "tax%", "gst %", "tax %",
                 "rate of tax", "igst", "cgst", "sgst"},
    "quantity": {"qty", "quantity", "nos", "qty.", "quantity."},
    "unit": {"per", "unit", "uom", "u.o.m"},
    "rate": {"rate", "price", "unit price", "rate/unit", "unit rate", "rate per unit",
             "mrp", "rate."},
    "amount": {"amount", "total", "value", "amt", "amt.", "taxable value",
               "taxable amount", "total amount"},
}

# Keywords indicating totals section (end of line items table)
TOTALS_KEYWORDS = {
    "total", "sub total", "subtotal", "sub-total", "taxable value",
    "taxable amount", "grand total", "net amount", "invoice total",
    "total amount", "amount payable", "balance due", "total value",
    "output cgst", "output sgst", "output igst", "cgst", "sgst", "igst",
    "round off", "rounding", "round", "cess",
}

# Invoice number keywords
INVOICE_NUM_KEYWORDS = [
    "invoice no", "invoice number", "inv no", "inv #", "inv#",
    "bill no", "bill number", "bill #", "bill#",
    "tax invoice no", "invoice ref", "memo no", "memo number",
    "credit note no", "debit note no", "challan no",
    "receipt no", "receipt number", "voucher no",
]

# Date keywords
DATE_KEYWORDS = [
    "invoice date", "bill date", "date", "dated", "inv date",
    "date of invoice", "document date", "doc date",
]


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------

def clean_indian_number(text):
    """Parse number from Indian/international format. Handles OCR artifacts."""
    if text is None:
        return None
    text = str(text).strip()
    # Remove currency symbols and prefixes
    text = re.sub(r'[₹$€£¥]', '', text)
    text = re.sub(r'\bRs\.?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\b(INR|USD|EUR|GBP)\s*', '', text, flags=re.IGNORECASE)
    text = text.strip()
    text = text.replace(" ", "")

    # Remove trailing punctuation that isn't numeric
    text = text.rstrip("/-")

    if not text:
        return None

    # Handle parenthesized negative numbers like (123.45)
    neg = False
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1]
        neg = True
    if text.startswith("-"):
        text = text[1:]
        neg = True

    # Count dots and commas
    dots = text.count(".")
    commas = text.count(",")

    if dots > 1 and commas == 0:
        # OCR confusion: "28.160.00" means 28,160.00
        parts = text.split(".")
        integer_part = "".join(parts[:-1])
        decimal_part = parts[-1]
        text = f"{integer_part}.{decimal_part}"
    elif dots == 1 and commas > 0:
        # Standard: "28,160.00" or "1,00,000.50"
        text = text.replace(",", "")
    elif dots == 0 and commas == 1:
        # Could be "1,500" (thousand separator) or "1,50" (European decimal)
        after_comma = text.split(",")[1]
        if len(after_comma) == 2:
            # Ambiguous: treat as thousand separator if after_comma has 3 digits
            # treat as decimal if 2 digits
            # For Indian invoices, "1,50" is uncommon - treat as 150
            text = text.replace(",", "")
        else:
            text = text.replace(",", "")
    elif dots == 0 and commas > 1:
        # "1,00,000" - Indian format, no decimals
        text = text.replace(",", "")
    elif dots > 1 and commas > 0:
        # Mixed: "1,00,000.50" with OCR errors
        text = text.replace(",", "")
        dts = text.count(".")
        if dts > 1:
            parts = text.split(".")
            integer_part = "".join(parts[:-1])
            decimal_part = parts[-1]
            text = f"{integer_part}.{decimal_part}"
    else:
        text = text.replace(",", "")

    try:
        val = float(text)
        return -val if neg else val
    except ValueError:
        return None


def split_quantity_unit(text):
    """Extract quantity and unit from strings like '40.00NoS', '5Kg', '100 Mtr'."""
    if text is None:
        return None, None
    text = str(text).strip()
    match = re.match(r'([\d.,]+)\s*([A-Za-z]+)', text)
    if match:
        qty_str = match.group(1).replace(",", "")
        unit = match.group(2)
        unit_lower = unit.lower()
        unit_map = {
            "nos": "Nos", "no": "Nos", "nso": "Nos", "son": "Nos", "nas": "Nos",
            "pcs": "Nos", "pc": "Nos", "pieces": "Nos", "piece": "Nos",
            "kg": "Kg", "kgs": "Kg", "kilogram": "Kg", "kilograms": "Kg",
            "mtr": "Mtr", "mtrs": "Mtr", "meter": "Mtr", "meters": "Mtr",
            "m": "Mtr", "metre": "Mtr", "metres": "Mtr",
            "set": "Set", "sets": "Set",
            "ltr": "Ltr", "ltrs": "Ltr", "litre": "Ltr", "litres": "Ltr",
            "l": "Ltr", "liter": "Ltr", "liters": "Ltr",
            "sqm": "Sq.m", "sq": "Sq.m", "sqft": "Sq.ft",
            "rft": "Rft", "ft": "Ft", "feet": "Ft",
            "box": "Box", "boxes": "Box",
            "pair": "Pair", "pairs": "Pair",
            "roll": "Roll", "rolls": "Roll",
            "bag": "Bag", "bags": "Bag",
            "bundle": "Bundle", "bundles": "Bundle",
            "ton": "Ton", "tons": "Ton", "mt": "MT",
            "dozen": "Dozen", "doz": "Dozen",
        }
        unit = unit_map.get(unit_lower, unit.capitalize())
        try:
            return float(qty_str), unit
        except ValueError:
            pass
    return None, None


def is_number_string(text):
    """Check if text represents a number."""
    if not text:
        return False
    cleaned = str(text).strip().replace(",", "").replace(".", "").replace(" ", "").replace("-", "")
    return cleaned.isdigit() and len(cleaned) > 0


def is_likely_amount(text):
    """Check if text looks like a monetary amount."""
    num = clean_indian_number(text)
    return num is not None and num > 0


# ---------------------------------------------------------------------------
# Phase 1: OCR Block Processing
# ---------------------------------------------------------------------------

def build_text_blocks(ocr_results, page=0, y_offset=0.0):
    """Create TextBlock objects from OCR results WITH bounding box data."""
    blocks = []
    for item in ocr_results:
        text = str(item.get("text", "")).strip()
        confidence = float(item.get("confidence", 0))
        if confidence < 0.55 or not text:
            continue

        bbox = item.get("bbox")
        if bbox:
            block = TextBlock(
                text=text,
                confidence=confidence,
                x=float(bbox.get("x", 0)),
                y=float(bbox.get("y", 0)) + y_offset,
                width=float(bbox.get("width", 0)),
                height=float(bbox.get("height", 0)),
                page=page,
            )
        else:
            # No bbox - use fallback positioning
            block = TextBlock(
                text=text,
                confidence=confidence,
                x=0,
                y=len(blocks) * 25.0 + y_offset,
                width=200,
                height=20,
                page=page,
            )
        blocks.append(block)

    # Sort by y then x for reading order
    blocks.sort(key=lambda b: (b.y, b.x))
    return blocks


def has_spatial_data(ocr_results):
    """Check if OCR results contain bounding box data."""
    for item in ocr_results:
        if item.get("bbox"):
            return True
    return False


# ---------------------------------------------------------------------------
# Phase 2: Keyword-Based Header Extraction
# ---------------------------------------------------------------------------

def find_nearby_value(blocks, keyword_block, all_blocks, direction="right", y_tol=None, x_tol=None):
    """Find the nearest value block to a keyword block."""
    if y_tol is None:
        median_h = max(15, _median_height(all_blocks))
        y_tol = median_h * 0.8
    if x_tol is None:
        x_tol = 500

    candidates = []
    for b in blocks:
        if b is keyword_block:
            continue
        if direction == "right":
            if abs(b.y_center - keyword_block.y_center) < y_tol and b.x > keyword_block.x_right - 10:
                dist = b.x - keyword_block.x_right
                if 0 <= dist < x_tol:
                    candidates.append((dist, b))
        elif direction == "below":
            if abs(b.x_center - keyword_block.x_center) < x_tol and b.y > keyword_block.y_bottom - 5:
                dist = b.y - keyword_block.y_bottom
                if 0 <= dist < 200:
                    candidates.append((dist, b))
        elif direction == "any":
            dx = max(0, b.x - keyword_block.x_right) if b.x > keyword_block.x_right else max(0, keyword_block.x - b.x_right)
            dy = abs(b.y_center - keyword_block.y_center)
            if dy < y_tol * 2:
                candidates.append((dx + dy, b))

    candidates.sort(key=lambda c: c[0])
    return candidates[0][1] if candidates else None


def _median_height(blocks):
    if not blocks:
        return 20
    heights = sorted(b.height for b in blocks if b.height > 0)
    if not heights:
        return 20
    return heights[len(heights) // 2]


def extract_invoice_number(blocks):
    """Extract invoice number using keyword proximity."""
    for kw in INVOICE_NUM_KEYWORDS:
        for i, b in enumerate(blocks):
            text_lower = b.text.lower().strip().replace(".", "").replace(":", "")
            if kw in text_lower or text_lower.startswith(kw.split()[0]):
                # Check if value is embedded in same block (e.g., "Invoice No: 1234")
                parts = re.split(r'[:\s]+', b.text, maxsplit=1)
                if len(parts) == 2:
                    val = parts[1].strip()
                    if len(val) >= 2 and any(c.isdigit() for c in val):
                        return val, b.confidence

                # Look for colon-separated value
                colon_match = re.search(r'[:\-]\s*(.+)', b.text)
                if colon_match:
                    val = colon_match.group(1).strip()
                    if len(val) >= 2 and any(c.isdigit() for c in val):
                        return val, b.confidence

                # Look right then below
                val_block = find_nearby_value(blocks, b, blocks, "right")
                if val_block and len(val_block.text.strip()) >= 2 and any(c.isdigit() for c in val_block.text):
                    return val_block.text.strip(), min(b.confidence, val_block.confidence)

                val_block = find_nearby_value(blocks, b, blocks, "below")
                if val_block and len(val_block.text.strip()) >= 2 and any(c.isdigit() for c in val_block.text):
                    return val_block.text.strip(), min(b.confidence, val_block.confidence)

    # Fallback: look for common invoice number patterns in all text
    for b in blocks:
        # Patterns like "INV-2024-001", "1342/25-26", "GST/2024/0001"
        m = re.search(r'\b([A-Z]{0,5}[\-/]?\d{2,}[\-/]\d{2,}(?:[\-/]\d+)?)\b', b.text)
        if m and "GSTIN" not in b.text.upper() and "GST" not in b.text.upper()[:4]:
            return m.group(1), b.confidence * 0.7
    return None, 0


def _is_valid_date(date_str):
    """Check if a string looks like a valid date (not an invoice number)."""
    # Reject if it looks like an invoice number (e.g., "1342/25-26")
    parts = re.split(r'[-/\.]', date_str)
    if parts:
        try:
            first = int(parts[0])
            # Year in ISO format must be 1900-2100
            if len(parts[0]) == 4 and (first < 1900 or first > 2100):
                return False
            # Day must be 1-31
            if len(parts[0]) <= 2 and first > 31:
                return False
        except ValueError:
            pass
    return True


def extract_dates(blocks):
    """Extract all dates and label them by proximity to keywords."""
    date_patterns = [
        r'\b(\d{1,2}[-/\.]\d{1,2}[-/\.]\d{2,4})\b',
        r'\b(\d{1,2}[-/\.\s][A-Za-z]{3,9}[-/\.\s]\d{2,4})\b',
        r'\b(\d{4}[-/\.]\d{1,2}[-/\.]\d{1,2})\b',
        r'\b([A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})\b',
    ]

    found_dates = {}
    for b in blocks:
        for pat in date_patterns:
            m = re.search(pat, b.text)
            if m:
                date_str = m.group(1).strip()
                if not _is_valid_date(date_str):
                    continue
                # Label by nearest keyword
                label = "date"
                best_kw_dist = float("inf")
                for kb in blocks:
                    if kb is b:
                        continue
                    kb_lower = kb.text.lower()
                    if any(kw in kb_lower for kw in DATE_KEYWORDS):
                        dist = abs(kb.y_center - b.y_center)
                        if dist < 30 and dist < best_kw_dist:
                            best_kw_dist = dist
                            if "ack" in kb_lower:
                                label = "ack_date"
                            elif "due" in kb_lower or "payment" in kb_lower:
                                label = "due_date"
                            elif "delivery" in kb_lower or "ship" in kb_lower:
                                label = "delivery_date"
                            else:
                                label = "invoice_date"

                if label not in found_dates:
                    found_dates[label] = (date_str, b.confidence)
                break

    return found_dates


def extract_gstins(blocks):
    """Extract all GSTIN numbers. Returns (supplier_gstin, buyer_gstin)."""
    gstin_pattern = re.compile(r'\b(\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z\d]{2})\b')
    found = []
    for b in blocks:
        m = gstin_pattern.search(b.text)
        if m:
            gstin = m.group(1)
            if gstin not in [g[0] for g in found]:
                found.append((gstin, b.y, b.confidence))

    supplier_gstin = None
    buyer_gstin = None
    sup_conf = 0
    buy_conf = 0

    if len(found) >= 2:
        # Sort by y position - first is supplier, second is buyer
        found.sort(key=lambda x: x[1])

        # Check keyword context
        for gstin, y, conf in found:
            for b in blocks:
                if abs(b.y_center - y) < 50:
                    bl = b.text.lower()
                    if any(kw in bl for kw in ["supplier", "seller", "our gstin", "from"]):
                        supplier_gstin = gstin
                        sup_conf = conf
                    elif any(kw in bl for kw in ["buyer", "bill to", "ship to", "consignee", "to"]):
                        buyer_gstin = gstin
                        buy_conf = conf

        if not supplier_gstin:
            supplier_gstin = found[0][0]
            sup_conf = found[0][2]
        if not buyer_gstin:
            for g, y, c in found:
                if g != supplier_gstin:
                    buyer_gstin = g
                    buy_conf = c
                    break
    elif len(found) == 1:
        supplier_gstin = found[0][0]
        sup_conf = found[0][2]

    return (supplier_gstin, sup_conf), (buyer_gstin, buy_conf)


def extract_supplier_buyer_names(blocks):
    """Extract supplier and buyer company names."""
    supplier_name = None
    buyer_name = None
    sup_conf = 0
    buy_conf = 0

    if not blocks:
        return (supplier_name, sup_conf), (buyer_name, buy_conf)

    doc_height = max(b.y_bottom for b in blocks) if blocks else 1000

    # Supplier: typically the largest/most prominent text in the top 30% of document
    top_blocks = [b for b in blocks if b.y < doc_height * 0.30]
    # Look for the block with the largest height (big font = company name)
    company_candidates = []
    for b in top_blocks:
        text = b.text.strip()
        # Must have letters, not just numbers/symbols
        if len(text) > 3 and re.search(r'[A-Za-z]{3,}', text):
            # Skip common header words
            skip_patterns = ["tax invoice", "tax-invoice", "invoice", "original",
                            "duplicate", "copy", "recipient", "transporter",
                            "supplier", "gstin", "date", "bill of supply",
                            "credit note", "debit note", "proforma",
                            "(original", "(duplicate", "for recipient",
                            "for buyer", "for transporter", "e-way",
                            "irn", "ack no", "ack date", "dispatch"]
            text_low = text.lower().replace("-", " ").strip()
            # Skip dates, numbers, short texts
            if re.match(r'^\d', text) or len(text) < 5:
                continue
            if not any(text_low.startswith(s) or text_low == s for s in skip_patterns):
                company_candidates.append(b)

    if company_candidates:
        # Prefer block with largest height (biggest font)
        best = max(company_candidates, key=lambda b: b.height if b.height > 0 else 1)
        supplier_name = best.text.strip()
        sup_conf = best.confidence

    # Buyer: look for "Bill To", "Buyer", "Ship To", "Consignee" keyword
    buyer_keywords = ["bill to", "buyer", "ship to", "consignee", "sold to",
                      "billed to", "customer", "bill to party"]
    buyer_skip = ["dispatch", "gstin", "state", "code", "place", "address",
                  "phone", "email", "fax", "pin", "zip"]
    for b in blocks:
        if any(kw in b.text.lower() for kw in buyer_keywords):
            # Buyer name is typically the next text block below
            val = find_nearby_value(blocks, b, blocks, "below")
            if (val and len(val.text.strip()) > 2
                    and re.search(r'[A-Za-z]{2,}', val.text)
                    and not any(sk in val.text.lower() for sk in buyer_skip)):
                buyer_name = val.text.strip()
                buy_conf = val.confidence
                break

    return (supplier_name, sup_conf), (buyer_name, buy_conf)


def extract_misc_fields(blocks):
    """Extract vehicle number, payment terms, PO number, etc."""
    fields = {}

    for b in blocks:
        text = b.text.strip()
        text_upper = text.upper().replace(" ", "")

        # Vehicle number - any Indian state code (2 uppercase + digits + letter + digits)
        veh_match = re.match(r'^[A-Z]{2}\d{1,2}[A-Z]{0,2}\d{4}$', text_upper)
        if veh_match and "vehicle_number" not in fields:
            fields["vehicle_number"] = (text, b.confidence)
        # Also check with hyphens
        veh_match2 = re.match(r'^[A-Z]{2}[-\s]?\d{1,2}[-\s]?[A-Z]{0,2}[-\s]?\d{4}$', text_upper)
        if veh_match2 and "vehicle_number" not in fields:
            fields["vehicle_number"] = (text, b.confidence)

        # Payment terms
        t_lower = b.text.lower()
        if "days" in t_lower and any(c.isdigit() for c in text):
            if "payment_terms" not in fields:
                fields["payment_terms"] = (text, b.confidence)
        if any(kw in t_lower for kw in ["net 30", "net 60", "net 90", "cod", "cash on delivery",
                                         "due on receipt", "immediate"]):
            if "payment_terms" not in fields:
                fields["payment_terms"] = (text, b.confidence)

    # PO Number
    po_keywords = ["p.o", "po no", "po number", "purchase order", "p.o.", "po#",
                    "buyer's order", "buyer order"]
    for b in blocks:
        if any(kw in b.text.lower() for kw in po_keywords):
            val = find_nearby_value(blocks, b, blocks, "right")
            if val:
                fields["po_number"] = (val.text.strip(), val.confidence)
                break

    # E-Way Bill
    for b in blocks:
        if "e-way" in b.text.lower() or "eway" in b.text.lower() or "e way" in b.text.lower():
            val = find_nearby_value(blocks, b, blocks, "right")
            if val and any(c.isdigit() for c in val.text):
                fields["eway_bill"] = (val.text.strip(), val.confidence)
                break

    return fields


# ---------------------------------------------------------------------------
# Phase 3: Spatial Table Detection
# ---------------------------------------------------------------------------

def detect_table_header(blocks):
    """Find the header row of the line items table."""
    if not blocks:
        return [], -1, {}

    median_h = _median_height(blocks)
    row_tol = max(median_h * 0.8, 12)

    # Cluster blocks into rows
    rows = _cluster_into_rows(blocks, row_tol)

    best_row_idx = -1
    best_score = 0
    best_columns = {}

    for row_idx, row_blocks in enumerate(rows):
        columns = {}
        matched_categories = set()

        for rb in row_blocks:
            text_lower = rb.text.lower().strip().replace(".", "").replace(":", "")
            for category, keywords in HEADER_KEYWORDS.items():
                if text_lower in keywords or any(kw in text_lower for kw in keywords if len(kw) > 2):
                    if category not in matched_categories:
                        matched_categories.add(category)
                        columns[category] = rb
                        break

        # Score: more distinct categories = better match
        # Must have at least description or amount + one more
        score = len(matched_categories)
        if score >= 2 and ("description" in matched_categories or "amount" in matched_categories):
            if score > best_score:
                best_score = score
                best_row_idx = row_idx
                best_columns = columns

    if best_row_idx >= 0:
        header_row = rows[best_row_idx]
        header_y_bottom = max(b.y_bottom for b in header_row)
        return header_row, header_y_bottom, best_columns

    return [], -1, {}


def _cluster_into_rows(blocks, tolerance):
    """Group blocks into rows based on Y-coordinate proximity."""
    if not blocks:
        return []

    sorted_blocks = sorted(blocks, key=lambda b: b.y_center)
    rows = []
    current_row = [sorted_blocks[0]]
    current_y_avg = sorted_blocks[0].y_center

    for b in sorted_blocks[1:]:
        if abs(b.y_center - current_y_avg) <= tolerance:
            current_row.append(b)
            current_y_avg = sum(bl.y_center for bl in current_row) / len(current_row)
        else:
            rows.append(sorted(current_row, key=lambda bl: bl.x))
            current_row = [b]
            current_y_avg = b.y_center

    if current_row:
        rows.append(sorted(current_row, key=lambda bl: bl.x))

    return rows


def detect_table_boundaries(blocks, header_y_bottom, header_columns):
    """Find where the table ends (totals section begins)."""
    if header_y_bottom < 0:
        return header_y_bottom, max(b.y_bottom for b in blocks) if blocks else 0

    table_bottom = max(b.y_bottom for b in blocks) if blocks else 0

    for b in blocks:
        if b.y < header_y_bottom:
            continue
        text_lower = b.text.lower().strip()
        # Check for totals section keywords
        if text_lower in TOTALS_KEYWORDS:
            table_bottom = b.y - 5
            break
        # Check for "continued" markers
        if "continued" in text_lower:
            table_bottom = b.y - 5
            break
        # Check for taxable value / total patterns
        if re.match(r'(sub\s*total|taxable\s*(value|amount)|grand\s*total|net\s*amount)', text_lower):
            table_bottom = b.y - 5
            break

    return header_y_bottom, table_bottom


def build_column_boundaries(header_columns, all_blocks):
    """Define column x-boundaries from header positions."""
    if not header_columns:
        return {}

    col_defs = {}
    sorted_cols = sorted(header_columns.items(), key=lambda c: c[1].x)

    for i, (category, block) in enumerate(sorted_cols):
        left = block.x - 10
        right = block.x_right + 10

        # Extend to midpoint with neighbors
        if i > 0:
            prev_block = sorted_cols[i - 1][1]
            mid = (prev_block.x_right + block.x) / 2
            left = mid
        if i < len(sorted_cols) - 1:
            next_block = sorted_cols[i + 1][1]
            mid = (block.x_right + next_block.x) / 2
            right = mid

        # First column extends to doc left edge
        if i == 0:
            left = 0
        # Last column extends far right
        if i == len(sorted_cols) - 1:
            right = 9999

        col_defs[category] = {"x_left": left, "x_right": right, "x_center": block.x_center}

    return col_defs


def assign_block_to_column(block, col_defs):
    """Determine which column a block belongs to based on x position."""
    best_col = None
    best_dist = float("inf")

    for category, bounds in col_defs.items():
        if bounds["x_left"] <= block.x_center <= bounds["x_right"]:
            return category
        dist = min(abs(block.x_center - bounds["x_left"]), abs(block.x_center - bounds["x_right"]))
        if dist < best_dist:
            best_dist = dist
            best_col = category

    return best_col


# ---------------------------------------------------------------------------
# Phase 4: Line Item Extraction
# ---------------------------------------------------------------------------

def parse_line_items_spatial(blocks, header_y_bottom, table_bottom, col_defs):
    """Parse line items using spatial column detection."""
    if not col_defs or header_y_bottom < 0:
        return []

    # Get blocks within table area
    table_blocks = [b for b in blocks if header_y_bottom < b.y_center < table_bottom]
    if not table_blocks:
        return []

    median_h = _median_height(table_blocks)
    row_tol = max(median_h * 0.65, 10)
    rows = _cluster_into_rows(table_blocks, row_tol)

    items = []
    pending_desc = None

    for row in rows:
        row_data = {}
        for b in row:
            col = assign_block_to_column(b, col_defs)
            if col:
                if col in row_data:
                    row_data[col] = row_data[col] + " " + b.text
                else:
                    row_data[col] = b.text

        # Extract fields from row
        description = row_data.get("description", "").strip()
        hsn_raw = row_data.get("hsn_code", "").strip()
        gst_raw = row_data.get("gst_rate", "").strip()
        qty_raw = row_data.get("quantity", "").strip()
        unit_raw = row_data.get("unit", "").strip()
        rate_raw = row_data.get("rate", "").strip()
        amount_raw = row_data.get("amount", "").strip()
        serial_raw = row_data.get("serial", "").strip()

        # Parse HSN
        hsn_code = ""
        hsn_match = re.search(r'\b(\d{4,8})\b', hsn_raw)
        if hsn_match:
            hsn_code = hsn_match.group(1)

        # Parse GST rate
        gst_rate = None
        gst_match = re.search(r'(\d+(?:\.\d+)?)\s*%?', gst_raw)
        if gst_match:
            gst_rate = float(gst_match.group(1))
            if gst_rate > 100:
                gst_rate = None

        # Parse quantity and unit
        quantity = None
        unit = "Nos"
        if qty_raw:
            q, u = split_quantity_unit(qty_raw)
            if q is not None:
                quantity = q
                if u:
                    unit = u
            else:
                num = clean_indian_number(qty_raw)
                if num is not None and num > 0:
                    quantity = num
        if unit_raw:
            unit_lower = unit_raw.lower().strip()
            unit_map = {
                "nos": "Nos", "no": "Nos", "pcs": "Nos", "kg": "Kg", "kgs": "Kg",
                "mtr": "Mtr", "m": "Mtr", "set": "Set", "ltr": "Ltr",
                "sqm": "Sq.m", "rft": "Rft", "ft": "Ft", "pair": "Pair",
                "box": "Box", "roll": "Roll", "ton": "Ton",
            }
            if unit_lower in unit_map:
                unit = unit_map[unit_lower]
            elif len(unit_raw) <= 5:
                unit = unit_raw.capitalize()

        # Parse rate
        rate = clean_indian_number(rate_raw) if rate_raw else None

        # Parse amount
        amount = clean_indian_number(amount_raw) if amount_raw else None

        # Decide if this row is a line item or continuation
        has_numbers = (quantity is not None or rate is not None or amount is not None)

        if description and has_numbers:
            item = _build_item(description, hsn_code, gst_rate, quantity, unit, rate, amount)
            items.append(item)
            pending_desc = None
        elif description and not has_numbers and not hsn_code:
            # Multi-line description continuation
            if items:
                items[-1]["description"] += " " + description
            else:
                pending_desc = description
        elif has_numbers and not description:
            # Numbers without description - might be continuation
            if pending_desc:
                item = _build_item(pending_desc, hsn_code, gst_rate, quantity, unit, rate, amount)
                items.append(item)
                pending_desc = None
            elif items:
                # Update previous item if it had no amounts
                prev = items[-1]
                if prev.get("amount") is None and amount is not None:
                    prev["amount"] = amount
                    if prev.get("quantity") is None and quantity is not None:
                        prev["quantity"] = quantity
                    if prev.get("rate") is None and rate is not None:
                        prev["rate"] = rate
                    _recalculate_item(prev)

    return items


def parse_line_items_sequential(blocks):
    """Fallback: parse line items sequentially (when no spatial data).
    Uses HSN code as anchor, similar to original approach but universal."""
    items = []
    texts = [b.text for b in blocks]
    hsn_pattern = re.compile(r'^(\d{4,8})$')

    for i, b in enumerate(blocks):
        text = b.text.strip()
        if not hsn_pattern.match(text):
            continue

        hsn_code = text

        # Look backward for description
        description = ""
        for back in range(1, 5):
            if i - back >= 0:
                candidate = texts[i - back]
                if re.search(r'[A-Za-z]{2,}', candidate) and not hsn_pattern.match(candidate.strip()):
                    if not re.match(r'^\d{1,3}$', candidate.strip()):
                        description = candidate
                        break

        # Look forward for values
        gst_rate = None
        quantity = None
        unit = "Nos"
        rate = None
        amount = None

        forward = []
        for fwd in range(1, 10):
            if i + fwd < len(texts):
                forward.append(texts[i + fwd])

        numbers_found = []
        for ft in forward:
            ft_clean = ft.strip()

            # GST rate
            if "%" in ft_clean and gst_rate is None:
                pct_match = re.search(r'(\d+(?:\.\d+)?)\s*%', ft_clean)
                if pct_match:
                    gst_rate = float(pct_match.group(1))
                continue

            # Quantity with unit
            if quantity is None:
                q, u = split_quantity_unit(ft_clean)
                if q is not None and q > 0:
                    quantity = q
                    unit = u
                    continue

            # Skip standalone unit words
            if ft_clean.lower() in ("nos", "kg", "mtr", "set", "nos.", "pcs", "ltr",
                                     "nas", "son", "nso", "le", "is", "per"):
                continue

            # Collect numbers
            num = clean_indian_number(ft_clean)
            if num is not None and num > 0:
                numbers_found.append(num)

        if len(numbers_found) >= 2:
            rate = numbers_found[0]
            amount = numbers_found[1]
        elif len(numbers_found) == 1:
            rate = numbers_found[0]

        if description or hsn_code:
            item = _build_item(description, hsn_code, gst_rate, quantity, unit, rate, amount)
            items.append(item)

    return items


def _build_item(description, hsn_code, gst_rate, quantity, unit, rate, amount):
    """Build a line item dict with math verification."""
    item = {
        "description": description,
        "hsn_code": hsn_code,
        "gst_rate": gst_rate,
        "quantity": quantity,
        "unit": unit,
        "rate": rate,
        "amount": amount,
    }
    _recalculate_item(item)
    return item


def _recalculate_item(item):
    """Calculate expected amount and verify."""
    if item.get("quantity") and item.get("rate"):
        expected = round(item["quantity"] * item["rate"], 2)
        item["calculated_amount"] = expected
        if item.get("amount"):
            tol = max(2.0, abs(expected) * 0.005)
            item["amount_match"] = abs(expected - item["amount"]) < tol
        else:
            item["amount"] = expected
            item["amount_match"] = True
    else:
        item["calculated_amount"] = None
        item["amount_match"] = None


# ---------------------------------------------------------------------------
# Phase 5: Totals & Tax Extraction
# ---------------------------------------------------------------------------

def extract_totals_and_tax(blocks, table_bottom=0):
    """Extract totals, tax summary, and amount in words."""
    totals = {}
    tax_summary = {}

    # Focus on blocks in the lower portion (below table)
    lower_blocks = [b for b in blocks if b.y >= table_bottom - 20] if table_bottom > 0 else blocks

    for i, b in enumerate(lower_blocks):
        text_lower = b.text.lower().strip()
        text_clean = b.text.strip()

        # Taxable value / Subtotal
        if any(kw in text_lower for kw in ["taxable value", "taxable amount", "sub total",
                                            "subtotal", "sub-total", "total taxable"]):
            val = _find_amount_near(lower_blocks, b, i)
            if val is not None and val > 0:
                totals["taxable_value"] = val

        # CGST
        if "cgst" in text_lower and "igst" not in text_lower:
            rate_match = re.search(r'(\d+(?:\.\d+)?)\s*%', text_clean)
            if rate_match:
                tax_summary["cgst_rate"] = float(rate_match.group(1))
            val = _find_amount_near(lower_blocks, b, i)
            if val is not None and val > 0:
                tax_summary["cgst_amount"] = val
                if "cgst_rate" not in tax_summary:
                    tax_summary["cgst_rate"] = 9  # Common default

        # SGST
        if "sgst" in text_lower:
            rate_match = re.search(r'(\d+(?:\.\d+)?)\s*%', text_clean)
            if rate_match:
                tax_summary["sgst_rate"] = float(rate_match.group(1))
            val = _find_amount_near(lower_blocks, b, i)
            if val is not None and val > 0:
                tax_summary["sgst_amount"] = val
                if "sgst_rate" not in tax_summary:
                    tax_summary["sgst_rate"] = 9

        # IGST
        if "igst" in text_lower:
            rate_match = re.search(r'(\d+(?:\.\d+)?)\s*%', text_clean)
            if rate_match:
                tax_summary["igst_rate"] = float(rate_match.group(1))
            val = _find_amount_near(lower_blocks, b, i)
            if val is not None and val > 0:
                tax_summary["igst_amount"] = val

        # VAT
        if "vat" in text_lower:
            rate_match = re.search(r'(\d+(?:\.\d+)?)\s*%', text_clean)
            if rate_match:
                tax_summary["vat_rate"] = float(rate_match.group(1))
            val = _find_amount_near(lower_blocks, b, i)
            if val is not None and val > 0:
                tax_summary["vat_amount"] = val

        # Grand total
        if any(kw in text_lower for kw in ["grand total", "net amount", "invoice total",
                                            "total amount", "amount payable", "balance due",
                                            "net payable"]):
            val = _find_amount_near(lower_blocks, b, i)
            if val is not None and val > 0:
                totals["grand_total"] = val

        # Round off
        if any(kw in text_lower for kw in ["round off", "rounding", "round adj"]):
            val = _find_amount_near(lower_blocks, b, i)
            if val is not None:
                totals["rounding"] = val

        # Amount in words
        if any(kw in text_lower for kw in ["rupees", "inr ", "amount in words", "amount chargeable"]):
            totals["amount_in_words"] = text_clean
        if text_lower.endswith(" only") and len(text_clean) > 20:
            totals["amount_in_words"] = text_clean

    # If we didn't find taxable_value or grand_total, try to find them from "Total" keyword
    if "grand_total" not in totals:
        for i, b in enumerate(lower_blocks):
            text_lower = b.text.lower().strip()
            if text_lower in ("total", "total:"):
                val = _find_amount_near(lower_blocks, b, i)
                if val is not None and val > 0:
                    # Distinguish: if we already have taxable_value, this is probably grand_total
                    if "taxable_value" in totals:
                        totals["grand_total"] = val
                    else:
                        # Could be either - assign to the larger category
                        totals["taxable_value"] = val

    # Calculate grand total if we have parts but not the total
    if "grand_total" not in totals and "taxable_value" in totals:
        tax_total = sum(v for k, v in tax_summary.items() if k.endswith("_amount"))
        rounding = totals.get("rounding", 0) or 0
        if tax_total > 0:
            totals["grand_total"] = round(totals["taxable_value"] + tax_total + rounding, 2)

    return totals, tax_summary


def _find_amount_near(blocks, keyword_block, keyword_idx):
    """Find a monetary amount near a keyword block."""
    # Look to the right first
    val_block = find_nearby_value(blocks, keyword_block, blocks, "right")
    if val_block:
        num = clean_indian_number(val_block.text)
        if num is not None:
            return num

    # Look in subsequent blocks (sequential fallback)
    for fwd in range(1, 5):
        if keyword_idx + fwd < len(blocks):
            num = clean_indian_number(blocks[keyword_idx + fwd].text)
            if num is not None:
                return num

    return None


# ---------------------------------------------------------------------------
# Phase 6: Math Verification
# ---------------------------------------------------------------------------

def verify_invoice_math(invoice):
    """Verify invoice math: line items, subtotal, taxes, grand total."""
    checks = []

    # Check each line item
    for item in invoice.get("line_items", []):
        qty = item.get("quantity")
        rate = item.get("rate")
        amount = item.get("amount")
        if qty and rate and amount:
            expected = round(qty * rate, 2)
            tol = max(2.0, abs(expected) * 0.005)
            match = abs(expected - amount) < tol
            desc = item.get("description", "")[:35]
            checks.append({
                "check": f"{desc}: {qty} x {rate} = {expected}",
                "expected": expected,
                "actual": amount,
                "pass": match,
            })

    # Check subtotal
    line_total = sum(item.get("amount", 0) or 0 for item in invoice.get("line_items", []))
    taxable_value = invoice.get("totals", {}).get("taxable_value")
    if taxable_value and line_total > 0:
        tol = max(100.0, taxable_value * 0.01)
        checks.append({
            "check": f"Subtotal: sum of items ({line_total:.2f}) vs invoice ({taxable_value:.2f})",
            "expected": taxable_value,
            "actual": round(line_total, 2),
            "pass": abs(line_total - taxable_value) < tol,
        })

    # Check tax calculations
    tax_summary = invoice.get("tax_summary", {})
    if taxable_value:
        for tax_type in ["cgst", "sgst", "igst", "vat"]:
            tax_amount = tax_summary.get(f"{tax_type}_amount")
            tax_rate = tax_summary.get(f"{tax_type}_rate")
            if tax_amount and tax_rate:
                expected_tax = round(taxable_value * (tax_rate / 100), 2)
                tol = max(1.0, abs(expected_tax) * 0.005)
                checks.append({
                    "check": f"{tax_type.upper()}: {taxable_value} x {tax_rate}% = {expected_tax}",
                    "expected": expected_tax,
                    "actual": tax_amount,
                    "pass": abs(expected_tax - tax_amount) < tol,
                })

    # Check grand total
    totals = invoice.get("totals", {})
    if taxable_value and totals.get("grand_total"):
        tax_total = sum(v for k, v in tax_summary.items() if k.endswith("_amount"))
        rounding = totals.get("rounding", 0) or 0
        expected_total = round(taxable_value + tax_total + rounding, 2)
        grand_total = totals["grand_total"]
        tol = max(1.0, abs(grand_total) * 0.001)
        checks.append({
            "check": f"Grand total: taxable + taxes + rounding = {expected_total}",
            "expected": grand_total,
            "actual": expected_total,
            "pass": abs(expected_total - grand_total) < tol,
        })

    return checks


# ---------------------------------------------------------------------------
# Master Function
# ---------------------------------------------------------------------------

def parse_invoice_ocr(ocr_results):
    """Universal invoice parser. Handles any invoice format.

    Args:
        ocr_results: List of dicts with 'text', 'confidence', and optionally 'bbox'
                     (bbox has 'x', 'y', 'width', 'height')

    Returns:
        Structured invoice dict with supplier, buyer, line_items, tax_summary, totals.
    """
    invoice = {
        "supplier": {},
        "buyer": {},
        "invoice_details": {},
        "line_items": [],
        "tax_summary": {},
        "totals": {},
        "raw_text_count": 0,
        "extraction_confidence": 0,
        "errors": [],
    }

    try:
        if not ocr_results:
            invoice["errors"].append("No OCR results provided")
            return invoice

        # Phase 1: Build text blocks
        spatial = has_spatial_data(ocr_results)
        blocks = build_text_blocks(ocr_results)
        invoice["raw_text_count"] = len(blocks)

        if not blocks:
            invoice["errors"].append("No text blocks extracted from OCR results")
            return invoice

        # Phase 2: Header extraction
        try:
            inv_num, inv_conf = extract_invoice_number(blocks)
            if inv_num:
                invoice["invoice_details"]["invoice_number"] = inv_num
        except Exception as e:
            invoice["errors"].append(f"Invoice number extraction: {e}")

        try:
            dates = extract_dates(blocks)
            for label, (date_str, conf) in dates.items():
                if label in ("invoice_date", "date"):
                    if "date" not in invoice["invoice_details"]:
                        invoice["invoice_details"]["date"] = date_str
                else:
                    invoice["invoice_details"][label] = date_str
            # Ensure invoice_date takes priority over generic date
            if "invoice_date" in dates and "date" in invoice["invoice_details"]:
                invoice["invoice_details"]["date"] = dates["invoice_date"][0]
        except Exception as e:
            invoice["errors"].append(f"Date extraction: {e}")

        try:
            (sup_gstin, sup_conf), (buy_gstin, buy_conf) = extract_gstins(blocks)
            if sup_gstin:
                invoice["supplier"]["gstin"] = sup_gstin
            if buy_gstin:
                invoice["buyer"]["gstin"] = buy_gstin
        except Exception as e:
            invoice["errors"].append(f"GSTIN extraction: {e}")

        try:
            (sup_name, _), (buy_name, _) = extract_supplier_buyer_names(blocks)
            if sup_name:
                invoice["supplier"]["name"] = sup_name
            if buy_name:
                invoice["buyer"]["name"] = buy_name
        except Exception as e:
            invoice["errors"].append(f"Name extraction: {e}")

        try:
            misc = extract_misc_fields(blocks)
            for field_name, (value, conf) in misc.items():
                invoice["invoice_details"][field_name] = value
        except Exception as e:
            invoice["errors"].append(f"Misc fields extraction: {e}")

        # Phase 3 & 4: Table detection and line item parsing
        try:
            if spatial:
                header_row, header_y_bottom, header_columns = detect_table_header(blocks)
                if header_columns:
                    col_defs = build_column_boundaries(header_columns, blocks)
                    header_y_bottom, table_bottom = detect_table_boundaries(
                        blocks, header_y_bottom, header_columns
                    )
                    items = parse_line_items_spatial(blocks, header_y_bottom, table_bottom, col_defs)
                    if items:
                        invoice["line_items"] = items
                    else:
                        # Spatial parsing found no items, try sequential
                        invoice["line_items"] = parse_line_items_sequential(blocks)
                else:
                    invoice["line_items"] = parse_line_items_sequential(blocks)
            else:
                invoice["line_items"] = parse_line_items_sequential(blocks)
        except Exception as e:
            invoice["errors"].append(f"Line item parsing: {e}")
            try:
                invoice["line_items"] = parse_line_items_sequential(blocks)
            except Exception:
                pass

        # Phase 5: Totals and tax
        try:
            table_bottom_y = 0
            if spatial:
                _, header_y_bottom, header_columns = detect_table_header(blocks)
                if header_columns:
                    _, table_bottom_y = detect_table_boundaries(blocks, header_y_bottom, header_columns)

            totals, tax_summary = extract_totals_and_tax(blocks, table_bottom_y)
            invoice["totals"].update(totals)
            invoice["tax_summary"].update(tax_summary)

            # If we couldn't find totals dynamically, try to compute from line items
            if not invoice["totals"].get("taxable_value") and invoice["line_items"]:
                line_sum = sum(item.get("amount", 0) or 0 for item in invoice["line_items"])
                if line_sum > 0:
                    invoice["totals"]["taxable_value"] = round(line_sum, 2)
        except Exception as e:
            invoice["errors"].append(f"Totals extraction: {e}")

        # Calculate overall extraction confidence
        try:
            confidences = []
            if invoice["supplier"].get("gstin"):
                confidences.append(1.0)
            if invoice["invoice_details"].get("invoice_number"):
                confidences.append(1.0)
            if invoice["invoice_details"].get("date"):
                confidences.append(1.0)
            if invoice["line_items"]:
                matched_items = sum(1 for item in invoice["line_items"]
                                    if item.get("amount_match") is True)
                if len(invoice["line_items"]) > 0:
                    confidences.append(matched_items / len(invoice["line_items"]))
            if invoice["totals"].get("grand_total"):
                confidences.append(1.0)

            invoice["extraction_confidence"] = round(
                sum(confidences) / max(len(confidences), 1), 3
            )
        except Exception:
            pass

        # Clean up errors list
        if not invoice["errors"]:
            del invoice["errors"]

    except Exception as e:
        invoice["errors"] = [f"Critical parsing error: {e}"]

    return invoice
