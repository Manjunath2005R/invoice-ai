from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
import os
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

router = APIRouter(prefix="/api", tags=["quotations"])


# ── Data Models ──
class SupplierCreate(BaseModel):
    name: str
    gstin: str
    contact_person: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None
    address: Optional[str] = None


class QuotationItemCreate(BaseModel):
    item_description: str
    hsn_code: Optional[str] = None
    unit: str = "Nos"
    quoted_rate: float
    gst_rate: float = 18.0


class QuotationCreate(BaseModel):
    supplier_id: str
    quotation_ref: Optional[str] = None
    items: list[QuotationItemCreate]


class QuotationItemUpdate(BaseModel):
    quoted_rate: float


# ── Supplier Endpoints ──
@router.get("/suppliers")
def list_suppliers():
    result = supabase.table("suppliers").select("*").order("name").execute()
    return {"suppliers": result.data}


@router.post("/suppliers")
def create_supplier(data: SupplierCreate):
    # Check if GSTIN already exists
    existing = supabase.table("suppliers").select("id").eq("gstin", data.gstin).execute()
    if existing.data:
        raise HTTPException(status_code=400, detail=f"Supplier with GSTIN {data.gstin} already exists")

    result = supabase.table("suppliers").insert(data.model_dump()).execute()
    return {"supplier": result.data[0]}


@router.get("/suppliers/{supplier_id}")
def get_supplier(supplier_id: str):
    result = supabase.table("suppliers").select("*").eq("id", supplier_id).execute()
    if not result.data:
        raise HTTPException(status_code=404, detail="Supplier not found")
    return {"supplier": result.data[0]}


@router.delete("/suppliers/{supplier_id}")
def delete_supplier(supplier_id: str):
    supabase.table("suppliers").delete().eq("id", supplier_id).execute()
    return {"message": "Supplier deleted"}


# ── Quotation Endpoints ──
@router.get("/suppliers/{supplier_id}/quotations")
def list_quotations(supplier_id: str):
    result = (
        supabase.table("quotations")
        .select("*")
        .eq("supplier_id", supplier_id)
        .order("created_at", desc=True)
        .execute()
    )
    return {"quotations": result.data}


@router.post("/quotations")
def create_quotation(data: QuotationCreate):
    # Create quotation header
    quotation = supabase.table("quotations").insert({
        "supplier_id": data.supplier_id,
        "quotation_ref": data.quotation_ref,
        "status": "active",
    }).execute()

    quotation_id = quotation.data[0]["id"]

    # Insert all items
    items_to_insert = []
    for item in data.items:
        items_to_insert.append({
            "quotation_id": quotation_id,
            "item_description": item.item_description,
            "normalized_description": item.item_description.lower().strip(),
            "hsn_code": item.hsn_code,
            "unit": item.unit,
            "quoted_rate": item.quoted_rate,
            "gst_rate": item.gst_rate,
        })

    if items_to_insert:
        supabase.table("quotation_items").insert(items_to_insert).execute()

    return {
        "quotation_id": quotation_id,
        "items_added": len(items_to_insert),
    }


@router.get("/quotations/{quotation_id}/items")
def list_quotation_items(quotation_id: str):
    result = (
        supabase.table("quotation_items")
        .select("*")
        .eq("quotation_id", quotation_id)
        .order("created_at")
        .execute()
    )
    return {"items": result.data}


@router.put("/quotation-items/{item_id}")
def update_quotation_item(item_id: str, data: QuotationItemUpdate):
    result = (
        supabase.table("quotation_items")
        .update({"quoted_rate": data.quoted_rate})
        .eq("id", item_id)
        .execute()
    )
    if not result.data:
        raise HTTPException(status_code=404, detail="Item not found")
    return {"item": result.data[0]}


@router.delete("/quotation-items/{item_id}")
def delete_quotation_item(item_id: str):
    supabase.table("quotation_items").delete().eq("id", item_id).execute()
    return {"message": "Item deleted"}


@router.post("/quotations/{quotation_id}/items")
def add_single_item(quotation_id: str, data: QuotationItemCreate):
    result = supabase.table("quotation_items").insert({
        "quotation_id": quotation_id,
        "item_description": data.item_description,
        "normalized_description": data.item_description.lower().strip(),
        "hsn_code": data.hsn_code,
        "unit": data.unit,
        "quoted_rate": data.quoted_rate,
        "gst_rate": data.gst_rate,
    }).execute()
    return {"item": result.data[0]}