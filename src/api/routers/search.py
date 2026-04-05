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
    limit: int = Query(default=20, ge=1, le=100),
    max_distance: float = Query(default=1.95, ge=0.0, le=2.0),
    searcher: HybridSearcher = Depends(get_searcher),
):
    t0 = time.perf_counter()
    results, filter_applied = searcher.search(q, limit=limit)
    latency_ms = (time.perf_counter() - t0) * 1000
    filtered = [r for r in results if r["_distance"] <= max_distance]
    metrics_store.log_search(q, len(filtered), [r["_distance"] for r in filtered], latency_ms, filter_applied)
    return {"query": q, "filter_applied": filter_applied, "count": len(filtered), "results": filtered}


@router.get("/collections/{cid}/search")
def api_collection_search(
    cid: str,
    q: str = Query(..., min_length=1),
    limit: int = Query(default=20, ge=1, le=100),
    max_distance: float = Query(default=1.95, ge=0.0, le=2.0),
    searcher: HybridSearcher = Depends(get_searcher),
):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)
    if not c["processed"]:
        raise HTTPException(400, "Collection not processed yet")

    t0 = time.perf_counter()
    vector = searcher._cached_text_embedding(q)
    base_filter = searcher._parse_query(q)

    # Combine collection filter with search filter
    coll_condition = FieldCondition(key="collection_id", match=MatchValue(value=cid))
    if base_filter and base_filter.must:
        combined = Filter(must=list(base_filter.must) + [coll_condition])
    else:
        combined = Filter(must=[coll_condition])

    try:
        response = searcher.client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=vector,
            query_filter=combined,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
    except Exception as e:
        print(f"[WARN] filter failed, retrying: {e}")
        response = searcher.client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=vector,
            query_filter=Filter(must=[coll_condition]),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )

    results = [{"_distance": round(2 * (1 - h.score), 6), **h.payload} for h in response.points]
    results.sort(key=lambda x: x["_distance"])
    filtered = [r for r in results if r["_distance"] <= max_distance]
    latency_ms = (time.perf_counter() - t0) * 1000
    metrics_store.log_search(q, len(filtered), [r["_distance"] for r in filtered], latency_ms, bool(base_filter and base_filter.must))

    return {
        "query": q,
        "count": len(filtered),
        "results": filtered,
    }
