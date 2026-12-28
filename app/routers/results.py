# Domain router — mounted only when ENABLE_DOMAIN_ROUTERS=true.
# Results are visible only when the related upload/field belongs to the caller.
from pathlib import Path
from typing import List

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.dependencies import get_db, get_current_active_user
from app.schemas.analysis import AnalysisResultOut, FieldHistoryItem, DiseaseSummaryItem, DetectionItem
from app.schemas.common import DataResponse
from app.services.field_service import get_owned_field_doc
from app.utils.validation import validate_object_id
from bson import ObjectId

router = APIRouter(
    prefix="/results",
    tags=["Results"],
)


def _build_result(doc: dict) -> AnalysisResultOut:
    return AnalysisResultOut(
        id=str(doc["_id"]),
        upload_id=doc["upload_id"],
        field_id=doc["field_id"],
        health_score=doc["health_score"],
        ndvi_mean=doc.get("ndvi_mean"),
        disease_summary=[DiseaseSummaryItem(**d) for d in doc.get("disease_summary", [])],
        detections=[DetectionItem(**d) for d in doc.get("detections", [])],
        point_cloud_url=doc.get("point_cloud_url"),
        report_pdf_url=doc.get("report_pdf_url"),
        processing_time_s=doc.get("processing_time_s"),
        created_at=doc["created_at"],
    )


async def _require_owned_upload(upload_id: str, owner_id: str, db) -> dict:
    validate_object_id(upload_id, "upload id")
    upload = await db.uploads.find_one(
        {"_id": ObjectId(upload_id), "uploaded_by": owner_id}
    )
    if not upload:
        raise HTTPException(status_code=404, detail="Result not found")
    return upload


@router.get(
    "/upload/{upload_id}",
    response_model=DataResponse[AnalysisResultOut],
    summary="Get analysis result for a specific upload",
)
async def get_by_upload(
    upload_id: str,
    current_user=Depends(get_current_active_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    await _require_owned_upload(upload_id, str(current_user["_id"]), db)
    doc = await db.analysis_results.find_one({"upload_id": upload_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Result not found — processing may still be running")
    return DataResponse(data=_build_result(doc))


@router.get(
    "/field/{field_id}",
    response_model=DataResponse[List[FieldHistoryItem]],
    summary="Get health history for a field (all scans)",
)
async def get_field_history(
    field_id: str,
    current_user=Depends(get_current_active_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    await get_owned_field_doc(field_id, str(current_user["_id"]), db)
    cursor = db.analysis_results.find(
        {"field_id": field_id},
        sort=[("created_at", -1)],
        limit=50,
        projection={"upload_id": 1, "health_score": 1, "disease_summary": 1, "created_at": 1},
    )
    history = []
    async for doc in cursor:
        disease_count = sum(
            d["count"] for d in doc.get("disease_summary", []) if d.get("severity") != "healthy"
        )
        history.append(FieldHistoryItem(
            upload_id=doc["upload_id"],
            health_score=doc["health_score"],
            disease_count=disease_count,
            created_at=doc["created_at"],
        ))
    return DataResponse(data=history)


@router.get(
    "/report/{upload_id}/pdf",
    summary="Download PDF report for an upload",
)
async def download_pdf(
    upload_id: str,
    current_user=Depends(get_current_active_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    try:
        await _require_owned_upload(upload_id, str(current_user["_id"]), db)
    except HTTPException as exc:
        if exc.status_code == 404:
            raise HTTPException(status_code=404, detail="PDF report not available")
        raise

    doc = await db.analysis_results.find_one(
        {"upload_id": upload_id}, projection={"report_pdf_url": 1}
    )
    if not doc or not doc.get("report_pdf_url"):
        raise HTTPException(status_code=404, detail="PDF report not available")

    pdf_path = Path(doc["report_pdf_url"])

    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF not found")

    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=pdf_path.name
    )
