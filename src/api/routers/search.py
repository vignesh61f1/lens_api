import time
from fastapi import APIRouter, HTTPException, Depends, Query
from qdrant_client.models import Filter, FieldCondition, MatchValue

from src.api.dependencies import get_searcher
from src.searcher import HybridSearcher
from src.collections_db import get_collection
from src.config import QDRANT_COLLECTION
from src import metrics_store

router = APIRouter(tags=["Search"])

@router.get("/search")
def search(
    q: str = Query(..., min_length=1),
    limit: int = Query(default=50, ge=1, le=200),
    searcher: HybridSearcher = Depends(get_searcher),
):
    t0 = time.perf_counter()
    results, filter_applied = searcher.search(q, limit=limit)
    latency_ms = (time.perf_counter() - t0) * 1000
    metrics_store.log_search(q, len(results), [r["_distance"] for r in results], latency_ms, filter_applied)
    return {"query": q, "filter_applied": filter_applied, "count": len(results), "results": results}


@router.get("/collections/{cid}/search")
def api_collection_search(
    cid: str,
    q: str = Query(..., min_length=1),
    limit: int = Query(default=50, ge=1, le=200),
    searcher: HybridSearcher = Depends(get_searcher),
):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)
    if not c["processed"]:
        raise HTTPException(400, "Collection not processed yet")

    t0 = time.perf_counter()
    results, filter_applied = searcher.search(q, limit=limit, collection_id=cid)
    latency_ms = (time.perf_counter() - t0) * 1000

    metrics_store.log_search(q, len(results), [r["_distance"] for r in results], latency_ms, bool(filter_applied))

    return {
        "query": q,
        "filter_applied": filter_applied,
        "count": len(results),
        "results": results,
    }
