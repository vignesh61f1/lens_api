import os
import threading

from fastapi import APIRouter, HTTPException, Depends, UploadFile, File, Query

from src.collections_db import get_collection, update_collection
from src.ingestor_runner import run_collection_ingestion, get_progress
from src.config import QDRANT_COLLECTION
from src.api.dependencies import get_db, get_models, get_searcher
from src.api.routers.collections import _count_images
from qdrant_client.models import Filter, FieldCondition, MatchValue

from src.models import AIModels
from src.database import VectorDB
from src.searcher import HybridSearcher

router = APIRouter(tags=["Processing"])

@router.post("/collections/{cid}/upload")
async def api_upload_images(cid: str, files: list[UploadFile] = File(...)):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)

    allowed = {".jpg", ".jpeg", ".png", ".webp"}
    saved = 0
    for f in files:
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in allowed:
            continue
        dest = os.path.join(c["path"], os.path.basename(f.filename))
        with open(dest, "wb") as fp:
            fp.write(await f.read())
        saved += 1

    # Update image count
    total = _count_images(c["path"])
    update_collection(cid, image_count=total, processed=0)
    return {"saved": saved, "total": total}

@router.post("/collections/{cid}/process")
def api_process_collection(
    cid: str, 
    force: bool = Query(default=False),
    models: AIModels = Depends(get_models),
    db: VectorDB = Depends(get_db),
    searcher: HybridSearcher = Depends(get_searcher)
):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)

    prog = get_progress(cid)
    if prog["status"] == "running":
        return {"status": "already_running"}

    # Incremental: skip filenames already in Qdrant for this collection
    skip_filenames = None
    if not force:
        try:
            client = db.get_client()
            existing = set()
            offset = None
            while True:
                result, offset = client.scroll(
                    collection_name=QDRANT_COLLECTION,
                    scroll_filter=Filter(must=[FieldCondition(key="collection_id", match=MatchValue(value=cid))]),
                    with_payload=True,
                    with_vectors=False,
                    limit=1000,
                    offset=offset,
                )
                for p in result:
                    fn = p.payload.get("filename")
                    if fn:
                        existing.add(fn)
                if offset is None:
                    break
            skip_filenames = existing if existing else None
        except Exception as e:
            print(f"[WARN] Could not fetch existing filenames: {e}")

    def on_complete(_total: int):
        actual_count = _count_images(c["path"])
        update_collection(cid, processed=1, image_count=actual_count)
        try:
            searcher._build_dynamic_vocabulary()
        except Exception as e:
            print(f"[WARN] vocab rebuild failed: {e}")

    threading.Thread(
        target=run_collection_ingestion,
        args=(cid, c["path"], models, db),
        kwargs={"on_complete": on_complete, "skip_filenames": skip_filenames},
        daemon=True,
    ).start()

    return {"status": "started"}


@router.get("/collections/{cid}/status")
def api_collection_status(cid: str):
    return get_progress(cid)
