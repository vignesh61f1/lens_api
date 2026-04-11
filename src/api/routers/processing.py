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


from collections import defaultdict
import glob
from src.ingestor import _compute_md5, _compute_phash, _phash_hamming
from src.database import filename_to_point_id
from pydantic import BaseModel

class DuplicateAction(BaseModel):
    keep_id: str
    delete_ids: list[str]

class FileDuplicateAction(BaseModel):
    keep: str
    delete: list[str]

def _scan_collection_images(directory: str) -> list:
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        paths.extend(glob.glob(os.path.join(directory, ext)))
        paths.extend(glob.glob(os.path.join(directory, ext.upper())))
    return sorted(set(paths))

@router.get("/collections/{cid}/duplicatesScanFiles")
def duplicates_scan_files(cid: str):
    """Scan raw files on disk for duplicates BEFORE processing. No Qdrant needed."""
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)

    files = _scan_collection_images(c["path"])
    if len(files) < 2:
        return {"exact_matches": [], "similar_matches": []}
    
    file_info = []
    for f in files:
        fname = os.path.basename(f)
        md5 = _compute_md5(f)
        phash = _compute_phash(f)
        file_info.append({
            "filename": fname,
            "filepath": os.path.abspath(f),
            "md5": md5,
            "phash": phash,
            "id": fname,
        })
    
    # Group by MD5
    md5_groups = defaultdict(list)
    for fi in file_info:
        if fi["md5"]:
            md5_groups[fi["md5"]].append(fi)
    exact_duplicates = [group for group in md5_groups.values() if len(group) > 1]
    
    # pHash clustering
    unclustered = list(file_info)
    phash_clusters = []
    while unclustered:
        seed = unclustered.pop(0)
        seed_ph = seed.get("phash")
        if not seed_ph:
            continue
        cluster = [seed]
        remaining = []
        for other in unclustered:
            other_ph = other.get("phash")
            if other_ph and _phash_hamming(seed_ph, other_ph) <= 5:
                cluster.append(other)
            else:
                remaining.append(other)
        if len(cluster) > 1:
            phash_clusters.append(cluster)
        unclustered = remaining
    
    exact_fnames = {fi["filename"] for group in exact_duplicates for fi in group}
    filtered_similar = []
    for cluster in phash_clusters:
        valid = [fi for fi in cluster if fi["filename"] not in exact_fnames]
        if len(valid) > 1:
            filtered_similar.append(valid)
    
    return {
        "exact_matches": exact_duplicates,
        "similar_matches": filtered_similar
    }

@router.post("/collections/{cid}/duplicatesResolveFiles")
def duplicates_resolve_files(cid: str, action: FileDuplicateAction):
    """Delete duplicate files from disk BEFORE processing."""
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)
    
    deleted = 0
    for fname in action.delete:
        fpath = os.path.join(c["path"], fname)
        if os.path.isfile(fpath):
            try:
                os.remove(fpath)
                deleted += 1
            except Exception as e:
                print(f"Failed to delete {fpath}: {e}")
    
    total = _count_images(c["path"])
    update_collection(cid, image_count=total)
    return {"status": "success", "deleted": deleted}

@router.get("/collections/{cid}/duplicatesScan")
def duplicates_scan(cid: str, db: VectorDB = Depends(get_db)):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)

    client = db.get_client()
    try:
        res, offset = client.scroll(
            collection_name=QDRANT_COLLECTION,
            scroll_filter=Filter(must=[FieldCondition(key="collection_id", match=MatchValue(value=cid))]),
            with_payload=True, limit=10000, with_vectors=False
        )
        points = res
    except Exception as e:
        raise HTTPException(500, str(e))
        
    md5_groups = defaultdict(list)

    for p in points:
        md5 = p.payload.get("md5")
        if md5:
            md5_groups[md5].append(p.payload)
            
    unclustered = list(points)
    phash_clusters = []
    
    while unclustered:
        seed = unclustered.pop(0)
        seed_ph = seed.payload.get("phash")
        if not seed_ph: continue
        
        cluster = [seed.payload]
        remaining = []
        for other in unclustered:
            other_ph = other.payload.get("phash")
            if other_ph and _phash_hamming(seed_ph, other_ph) <= 5:
                cluster.append(other.payload)
            else:
                remaining.append(other)
                
        if len(cluster) > 1:
            phash_clusters.append(cluster)
        unclustered = remaining
        
    exact_duplicates = [group for group in md5_groups.values() if len(group) > 1]

    exact_ids = {img["id"] for group in exact_duplicates for img in group}
    filtered_similar = []
    for cluster in phash_clusters:
        valid_cluster = [img for img in cluster if img["id"] not in exact_ids]
        if len(valid_cluster) > 1:
            filtered_similar.append(valid_cluster)
            
    return {
        "exact_matches": exact_duplicates,
        "similar_matches": filtered_similar
    }

@router.post("/collections/{cid}/duplicatesResolve")
def duplicates_resolve(cid: str, action: DuplicateAction, db: VectorDB = Depends(get_db)):
    c = get_collection(cid)
    if not c:
        raise HTTPException(404)
        
    client = db.get_client()
    for del_id in action.delete_ids:
        res, _ = client.scroll(
            collection_name=QDRANT_COLLECTION,
            scroll_filter=Filter(must=[FieldCondition(key="id", match=MatchValue(value=del_id))]),
            with_payload=True, limit=1
        )
        if res:
            filepath = res[0].payload.get("filepath")
            if filepath and os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except Exception as e:
                    print(f"Failed to delete {filepath}: {e}")
                
            client.delete(collection_name=QDRANT_COLLECTION, points_selector=[filename_to_point_id(del_id)])
            
    total = _count_images(c["path"])
    update_collection(cid, image_count=total)
    
    return {"status": "success", "deleted": len(action.delete_ids)}
