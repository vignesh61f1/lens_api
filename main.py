import os
import sys
import shutil
import threading
import glob as _glob

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware

from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager
from qdrant_client.models import Filter, FieldCondition, MatchValue

from src.models import AIModels
from src.database import VectorDB
from src.searcher import HybridSearcher
from src.config import  QDRANT_COLLECTION

from collections_db import (
    init_db, create_collection, list_collections,
    get_collection, update_collection, delete_collection,
)
from ingestor_runner import run_collection_ingestion, get_progress

COLLECTIONS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "collections"
)

_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    os.makedirs(COLLECTIONS_DIR, exist_ok=True)
    models = AIModels()
    db = VectorDB()
    _state["models"] = models
    _state["db"] = db
    _state["searcher"] = HybridSearcher(models, db)
    yield
    _state.clear()


app = FastAPI(title="Semantic Image Search API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)




# ── Legacy search (single global collection) ──────────────────────────────────

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/search")
def search(
    q: str = Query(..., min_length=1),
    limit: int = Query(default=20, ge=1, le=100),
    max_distance: float = Query(default=1.95, ge=0.0, le=2.0),
):
    searcher: HybridSearcher = _state.get("searcher")
    if not searcher:
        raise HTTPException(503, "System not ready")
    results, filter_applied = searcher.search(q, limit=limit)
    filtered = [r for r in results if r["_distance"] <= max_distance]
    return {"query": q, "filter_applied": filter_applied, "count": len(filtered), "results": filtered}


@app.get("/health")
def health():
    return {"status": "ok"}


# ── Collections ────────────────────────────────────────────────────────────────

class CollectionCreate(BaseModel):
    name: str


@app.post("/collections")
def api_create_collection(body: CollectionCreate):
    coll = create_collection(body.name, "")
    coll_dir = os.path.join(COLLECTIONS_DIR, coll["id"])
    os.makedirs(coll_dir, exist_ok=True)
    update_collection(coll["id"], path=coll_dir)
    coll["path"] = coll_dir
    return coll


@app.get("/collections")
def api_list_collections():
    colls = list_collections()
    for c in colls:
        c["thumbnail"] = _get_thumbnail_url(c["id"], c["path"])
    return colls


@app.get("/collections/{cid}")
def api_get_collection(cid: str):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404, "Collection not found")
    c["thumbnail"] = _get_thumbnail_url(cid, c["path"])
    return c


@app.delete("/collections/{cid}")
def api_delete_collection(cid: str):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)
    if c["path"] and os.path.isdir(c["path"]):
        shutil.rmtree(c["path"], ignore_errors=True)
    # Remove from Qdrant
    try:
        client = _state["db"].get_client()
        client.delete(
            collection_name=QDRANT_COLLECTION,
            points_selector={"filter": {"must": [{"key": "collection_id", "match": {"value": cid}}]}},
        )
    except Exception as e:
        print(f"[WARN] Qdrant delete failed: {e}")
    delete_collection(cid)
    return {"ok": True}


# ── Upload ─────────────────────────────────────────────────────────────────────

@app.post("/collections/{cid}/upload")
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


# ── Process ────────────────────────────────────────────────────────────────────

@app.post("/collections/{cid}/process")
def api_process_collection(cid: str, force: bool = Query(default=False)):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)

    prog = get_progress(cid)
    if prog["status"] == "running":
        return {"status": "already_running"}

    models: AIModels = _state["models"]
    db: VectorDB = _state["db"]
    searcher: HybridSearcher = _state["searcher"]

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


@app.get("/collections/{cid}/status")
def api_collection_status(cid: str):
    return get_progress(cid)


# ── Images listing ─────────────────────────────────────────────────────────────

@app.get("/collections/{cid}/images")
def api_list_images(cid: str):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)

    if c["processed"]:
        # Return Qdrant data with captions + metadata
        client = _state["db"].get_client()
        records = []
        offset = None
        while True:
            result, offset = client.scroll(
                collection_name=QDRANT_COLLECTION,
                scroll_filter=Filter(must=[FieldCondition(key="collection_id", match=MatchValue(value=cid))]),
                with_payload=True,
                with_vectors=False,
                limit=500,
                offset=offset,
            )
            records.extend([p.payload for p in result])
            if offset is None:
                break
        return {"processed": True, "images": records}
    else:
        # Return raw filenames from disk
        files = _scan_images(c["path"])
        images = [{"filename": os.path.basename(f)} for f in files]
        return {"processed": False, "images": images}


# ── Collection-scoped search ───────────────────────────────────────────────────

@app.get("/collections/{cid}/search")
def api_collection_search(
    cid: str,
    q: str = Query(..., min_length=1),
    limit: int = Query(default=20, ge=1, le=100),
    max_distance: float = Query(default=1.95, ge=0.0, le=2.0),
):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)
    if not c["processed"]:
        raise HTTPException(400, "Collection not processed yet")

    searcher: HybridSearcher = _state.get("searcher")
    if not searcher:
        raise HTTPException(503, "System not ready")

    vector = searcher._cached_text_embedding(q)
    base_filter = searcher._parse_query(q)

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

    return {
        "query": q,
        "count": len(filtered),
        "results": filtered,
    }


# ── Image serving ──────────────────────────────────────────────────────────────

@app.get("/collections/{cid}/img/{filename}")
def serve_collection_image(cid: str, filename: str):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)
    # Sanitize filename — no path traversal
    filename = os.path.basename(filename)
    allowed = {".jpg", ".jpeg", ".png", ".webp"}
    if os.path.splitext(filename)[1].lower() not in allowed:
        raise HTTPException(400)
    path = os.path.join(c["path"], filename)
    if not os.path.isfile(path):
        raise HTTPException(404)
    return FileResponse(path)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _scan_images(directory: str) -> list:
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        paths.extend(_glob.glob(os.path.join(directory, ext)))
        paths.extend(_glob.glob(os.path.join(directory, ext.upper())))
    return list(set(paths))


def _count_images(directory: str) -> int:
    return len(_scan_images(directory))


def _get_thumbnail_url(cid: str, directory: str) -> str | None:
    if not directory or not os.path.isdir(directory):
        return None
    imgs = _scan_images(directory)
    if not imgs:
        return None
    filename = os.path.basename(sorted(imgs)[0])
    return f"/collections/{cid}/img/{filename}"
