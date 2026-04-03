import os
import shutil
import glob

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse
from pydantic import BaseModel
from qdrant_client.models import Filter, FieldCondition, MatchValue

from src.collections_db import (
    create_collection, list_collections,
    get_collection, update_collection, delete_collection
)
from src.config import COLLECTIONS_DIR, QDRANT_COLLECTION
from src.api.dependencies import get_db
from src.schemas import CollectionCreate
from src.database import VectorDB

router = APIRouter(tags=["Collections"])

# ── Helpers ────────────────────────────────────────────────────────────────────

def _scan_images(directory: str) -> list:
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        paths.extend(glob.glob(os.path.join(directory, ext)))
        paths.extend(glob.glob(os.path.join(directory, ext.upper())))
    return list(set(paths))

def _count_images(directory: str) -> int:
    return len(_scan_images(directory))

def _get_thumbnail_url(collection: dict) -> str | None:
    cid = collection["id"]
    directory = collection["path"]
    custom_thumb = collection.get("thumbnail_file")

    if not directory or not os.path.isdir(directory):
        return None
    
    # Priority 1: Custom thumbnail from DB
    if custom_thumb:
        thumb_path = os.path.join(directory, custom_thumb)
        if os.path.isfile(thumb_path):
            return f"/collections/{cid}/img/{custom_thumb}"

    # Priority 2: Auto-select (first image)
    imgs = _scan_images(directory)
    if not imgs:
        return None
    filename = os.path.basename(sorted(imgs)[0])
    return f"/collections/{cid}/img/{filename}"

# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.post("/collections")
def api_create_collection(body: CollectionCreate):
    coll = create_collection(body.name, "")
    coll_dir = os.path.join(COLLECTIONS_DIR, coll["id"])
    os.makedirs(coll_dir, exist_ok=True)
    update_collection(coll["id"], path=coll_dir)
    coll["path"] = coll_dir
    return coll


@router.get("/collections")
def api_list_collections():
    colls = list_collections()
    for c in colls:
        c["thumbnail"] = _get_thumbnail_url(dict(c))
    return colls


@router.get("/collections/{cid}")
def api_get_collection(cid: str):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404, "Collection not found")
    c["thumbnail"] = _get_thumbnail_url(c)
    return c


class ThumbnailUpdate(BaseModel):
    filename: str

@router.patch("/collections/{cid}/thumbnail")
def api_set_thumbnail(cid: str, body: ThumbnailUpdate):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)
    
    # Verify image exists
    path = os.path.join(c["path"], body.filename)
    if not os.path.isfile(path):
        raise HTTPException(400, "Image not found in collection")
        
    update_collection(cid, thumbnail_file=body.filename)
    return {"ok": True, "thumbnail": f"/collections/{cid}/img/{body.filename}"}


@router.delete("/collections/{cid}")
def api_delete_collection(cid: str, db: VectorDB = Depends(get_db)):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)
    if c["path"] and os.path.isdir(c["path"]):
        shutil.rmtree(c["path"], ignore_errors=True)
    # Remove from Qdrant
    try:
        client = db.get_client()
        client.delete(
            collection_name=QDRANT_COLLECTION,
            points_selector={"filter": {"must": [{"key": "collection_id", "match": {"value": cid}}]}},
        )
    except Exception as e:
        print(f"[WARN] Qdrant delete failed: {e}")
    delete_collection(cid)
    return {"ok": True}


@router.get("/collections/{cid}/images")
def api_list_images(cid: str, db: VectorDB = Depends(get_db)):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)

    if c["processed"]:
        # Return Qdrant data with captions + metadata
        client = db.get_client()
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


@router.get("/collections/{cid}/img/{filename}")
def serve_collection_image(cid: str, filename: str):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)
    
    # Sanitize & Resolve path
    filename = os.path.basename(filename)
    path = os.path.join(c["path"], filename)
    
    # Robust Fallback: if absolute path in DB is stale, look in current COLLECTIONS_DIR
    if not os.path.isfile(path):
        fallback_path = os.path.join(COLLECTIONS_DIR, cid, filename)
        if os.path.isfile(fallback_path):
            path = fallback_path
        else:
            raise HTTPException(404, "Image not found on disk")
            
    return FileResponse(path)
