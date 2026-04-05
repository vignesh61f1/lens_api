from fastapi import APIRouter, Depends
from src.api.dependencies import get_db
from src.database import VectorDB
from src.config import QDRANT_COLLECTION
from src.collections_db import list_collections
from src import metrics_store

router = APIRouter(tags=["Analytics"])

METADATA_FIELDS = ["camera", "lens", "location", "iso", "aperture", "focal_length"]


@router.get("/analytics")
def get_analytics(db: VectorDB = Depends(get_db)):
    client = db.get_client()

    # --- System stats from Qdrant + SQLite ---
    try:
        info = client.get_collection(QDRANT_COLLECTION)
        total_images = info.points_count
    except Exception:
        total_images = 0

    collections = list_collections()
    total_collections = len(collections)
    processed_collections = sum(1 for c in collections if c.get("processed"))

    # --- Metadata coverage (sample up to 1000 records) ---
    coverage_counts = {f: 0 for f in METADATA_FIELDS}
    sample_count = 0
    try:
        records, _ = client.scroll(
            collection_name=QDRANT_COLLECTION,
            limit=1000,
            with_payload=True,
            with_vectors=False,
        )
        sample_count = len(records)
        for point in records:
            payload = point.payload or {}
            for field in METADATA_FIELDS:
                val = payload.get(field, "Unknown")
                if val and val not in ("Unknown", "", None):
                    coverage_counts[field] += 1
    except Exception:
        pass

    metadata_coverage = {
        field: round(coverage_counts[field] / sample_count * 100, 1) if sample_count > 0 else 0.0
        for field in METADATA_FIELDS
    }

    return {
        "system": {
            "total_collections": total_collections,
            "processed_collections": processed_collections,
            "total_images": total_images,
        },
        "search": metrics_store.get_search_stats(),
        "ingestion": metrics_store.get_ingestion_stats(),
        "metadata_coverage": metadata_coverage,
    }
