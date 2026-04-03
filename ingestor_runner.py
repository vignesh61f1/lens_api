import threading
from src.ingestor import run_ingestion
from src.models import AIModels
from src.database import VectorDB

_progress: dict = {}


def get_progress(collection_id: str) -> dict:
    return _progress.get(collection_id, {"status": "idle", "percent": 0, "message": ""})


def run_collection_ingestion(
    collection_id: str,
    image_dir: str,
    models: AIModels,
    db: VectorDB,
    on_complete=None,
    skip_filenames=None,
):
    _progress[collection_id] = {"status": "running", "percent": 0, "message": "Starting..."}

    def _callback(percent, message):
        _progress[collection_id] = {"status": "running", "percent": percent, "message": message}

    try:
        total = run_ingestion(
            image_dir=image_dir,
            collection_id=collection_id,
            db=db,
            models=models,
            progress_callback=_callback,
            skip_filenames=skip_filenames,
        )
        msg = "Already up to date" if total == 0 else f"Indexed {total} new images"
        _progress[collection_id] = {"status": "done", "percent": 100, "message": msg}
        if on_complete:
            on_complete(total)
    except Exception as e:
        _progress[collection_id] = {"status": "error", "percent": 0, "message": str(e)}
