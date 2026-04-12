import os
import glob
import time
import threading
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from tqdm import tqdm
from src.config import  BATCH_SIZE, CAPTION_BATCH_SIZE
from src.models import AIModels
from src.database import VectorDB
from src import metrics_store


def extract_metadata(image_path):
    metadata = {
        "timestamp": "Unknown",
        "camera": "Unknown",
        "resolution": "Unknown",
        "format": "Unknown",
        "lens": "Unknown",
        "orientation": "Unknown",
    }

    try:
        with Image.open(image_path) as img:
            # 1. Format and Size
            metadata["format"] = img.format or "Unknown"
            metadata["resolution"] = f"{img.width} x {img.height}"

            # Determine orientation from dimensions
            if img.width > img.height:
                metadata["orientation"] = "Landscape"
            elif img.height > img.width:
                metadata["orientation"] = "Portrait"
            else:
                metadata["orientation"] = "Square"

            # 2. EXIF Data — extract all available fields
            exif = img._getexif()
            if exif:
                for tag_id, value in exif.items():
                    tag_name = TAGS.get(tag_id, tag_id)

                    if tag_name == "DateTimeOriginal":
                        metadata["timestamp"] = str(value)

                    elif tag_name == "Make":
                        metadata["camera"] = str(value).strip()

                    elif tag_name == "Model":
                        if metadata["camera"] != "Unknown":
                            metadata["camera"] += f" {str(value).strip()}"
                        else:
                            metadata["camera"] = str(value).strip()

                    elif tag_name == "LensModel":
                        metadata["lens"] = str(value).strip()

    except Exception as e:
        print(f"Warning: Could not extract metadata from {image_path}: {e}")

    return metadata


# main functioning loop
def run_ingestion(image_dir=None, collection_id=None, db=None, models=None, progress_callback=None, skip_filenames=None):
    if not image_dir:
        raise ValueError("image_dir must be provided")
    print(f"Starting Ingestion Pipeline...")

    # 1. Initialize DB and Models
    db = db or VectorDB()
    models = models or AIModels()

    # 2. Find Original Images
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.webp")
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(image_dir, ext)))
        image_paths.extend(glob.glob(os.path.join(image_dir, ext.upper())))

    image_paths = list(set(image_paths))

    if skip_filenames:
        image_paths = [p for p in image_paths if os.path.basename(p) not in skip_filenames]

    if not image_paths:
        print(f"No new images to index in {image_dir}")
        return 0

    # Split into SigLIP batches (large) then caption sub-batches (small)
    siglip_batches = [
        image_paths[i : i + BATCH_SIZE]
        for i in range(0, len(image_paths), BATCH_SIZE)
    ]
    total_batches = len(siglip_batches)
    print(f"Found {len(image_paths)} images | {total_batches} SigLIP batches (size {BATCH_SIZE}), caption sub-batches of {CAPTION_BATCH_SIZE}")

    # --- Opt 3: Async SigLIP prefetch ---
    # Pre-compute vectors for batch N+1 while Florence-2 processes batch N
    prefetch_result = {"vectors": None, "paths": None, "siglip_ms": 0.0}
    prefetch_event = threading.Event()
    total_siglip_ms = 0.0
    total_florence_ms = 0.0
    ingest_start = time.perf_counter()

    def prefetch_siglip(paths):
        _t = time.perf_counter()
        prefetch_result["vectors"] = models.get_image_embeddings_batch(paths)
        prefetch_result["paths"] = paths
        prefetch_result["siglip_ms"] = (time.perf_counter() - _t) * 1000
        prefetch_event.set()

    # Kick off first batch immediately
    prefetch_thread = threading.Thread(target=prefetch_siglip, args=(siglip_batches[0],))
    prefetch_thread.start()

    # 3. Process and Insert
    for batch_idx, batch_paths in enumerate(tqdm(siglip_batches, desc="Batches")):

        # Wait for prefetched vectors for this batch
        prefetch_event.wait()
        vectors = prefetch_result["vectors"]
        total_siglip_ms += prefetch_result.get("siglip_ms", 0.0)
        prefetch_event.clear()

        # Kick off SigLIP for next batch immediately (async)
        if batch_idx + 1 < total_batches:
            next_thread = threading.Thread(
                target=prefetch_siglip, args=(siglip_batches[batch_idx + 1],)
            )
            next_thread.start()

        # --- Opt 1: Florence-2 batched captioning ---
        _florence_t = time.perf_counter()
        captions = []
        for k in range(0, len(batch_paths), CAPTION_BATCH_SIZE):
            sub_batch = batch_paths[k : k + CAPTION_BATCH_SIZE]
            captions.extend(models.generate_captions_batch(sub_batch))
        total_florence_ms += (time.perf_counter() - _florence_t) * 1000

        # Build records
        batch_data = []
        for j, path in enumerate(batch_paths):
            try:
                meta = extract_metadata(path)
                filename = os.path.basename(path)
                year = None
                try:
                    year = int(meta["timestamp"][:4])
                except (ValueError, TypeError):
                    pass

                record_id = f"{collection_id}/{filename}" if collection_id else filename
                batch_data.append({
                    "id": record_id,
                    "filename": filename,
                    "filepath": os.path.abspath(path),
                    "collection_id": collection_id,
                    "vector": vectors[j],
                    "caption": captions[j],
                    "timestamp": meta["timestamp"],
                    "camera": meta["camera"],
                    "resolution": meta["resolution"],
                    "format": meta["format"],
                    "lens": meta["lens"],
                    "orientation": meta["orientation"],
                    "year": year,
                })
            except Exception as e:
                print(f"\n[ERROR] Failed to process {path}: {e}")

        if batch_data:
            try:
                db.upsert_batch(batch_data)
            except Exception as e:
                print(f"\n[DB ERROR] Failed to save batch: {e}")

        if progress_callback:
            done = min((batch_idx + 1) * BATCH_SIZE, len(image_paths))
            progress_callback(int(done / len(image_paths) * 100), f"Indexed {done}/{len(image_paths)} images")

    total_ms = (time.perf_counter() - ingest_start) * 1000
    metrics_store.log_ingestion(
        collection_id=collection_id or "unknown",
        total_images=len(image_paths),
        siglip_ms=total_siglip_ms,
        florence_ms=total_florence_ms,
        total_ms=total_ms,
    )
    print("\n" + "=" * 50)
    print("INGESTION COMPLETE")
    print(f"Total Images Indexed: {len(image_paths)}")
    print(f"SigLIP: {total_siglip_ms:.0f}ms | Florence-2: {total_florence_ms:.0f}ms | Total: {total_ms:.0f}ms")
    print("=" * 50)
    return len(image_paths)


if __name__ == "__main__":
    run_ingestion()
