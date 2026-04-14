import os
import glob
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from PIL.ExifTags import TAGS
from tqdm import tqdm
from src.config import BATCH_SIZE, CAPTION_BATCH_SIZE
from src.models import AIModels
from src.database import VectorDB
from src import metrics_store
import hashlib
import re

try:
    import imagehash
except ImportError:
    imagehash = None

STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then",
    "of", "in", "on", "at", "to", "for", "with", "about",
    "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "from", "up",
    "down", "out", "off", "over", "under", "again",
    "further", "once", "here", "there", "when", "where",
    "why", "how", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too",
    "very", "s", "t", "can", "will", "just", "don",
    "should", "now", "photo", "image", "find", "search",
    "show", "taken", "captured", "shot", "picture",
    "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "this", "that"
}


def compute_md5(path: str) -> str:
    md5 = hashlib.md5()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                md5.update(chunk)
    except Exception:
        pass
    return md5.hexdigest()


def compute_phash(path: str) -> str:
    if not imagehash:
        return None
    try:
        return str(imagehash.phash(Image.open(path)))
    except Exception:
        return None


def phash_hamming(a: str, b: str) -> int:
    try:
        int_a = int(a, 16)
        int_b = int(b, 16)
        return bin(int_a ^ int_b).count("1")
    except (TypeError, ValueError):
        return 999


def extract_caption_keywords(caption: str) -> str:
    tokens = re.split(r"[\s\W]+", caption.lower())
    valid = []
    for t in tokens:
        if len(t) >= 2 and t not in STOP_WORDS:
            if t not in valid:
                valid.append(t)
    return " ".join(valid)

MAX_SCENE_TAGS = 8


def extract_scene_tags(caption: str) -> str:
    """Extract up to MAX_SCENE_TAGS dynamic tags from the caption text.

    Works by tokenising the caption, discarding stopwords and very short
    tokens, then returning the first unique survivors.  Because the caption
    is already produced by Florence-2 <MORE_DETAILED_CAPTION>, this adds
    zero processing overhead while allowing *any* subject (spaceship,
    lightsaber, sushi …) to surface as a tag.
    """
    tokens = re.split(r"[\s\W]+", caption.lower())
    tags: list[str] = []
    for t in tokens:
        if len(t) >= 3 and t not in STOP_WORDS and t not in tags:
            tags.append(t)
            if len(tags) >= MAX_SCENE_TAGS:
                break
    return " ".join(tags)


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
            metadata["format"] = img.format or "Unknown"
            metadata["resolution"] = f"{img.width} x {img.height}"

            if img.width > img.height:
                metadata["orientation"] = "Landscape"
            elif img.height > img.width:
                metadata["orientation"] = "Portrait"
            else:
                metadata["orientation"] = "Square"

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
def run_ingestion(
    image_dir=None,
    collection_id=None,
    db=None,
    models=None,
    progress_callback=None,
    skip_filenames=None,
):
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
        image_paths = [
            p for p in image_paths if os.path.basename(p) not in skip_filenames
        ]

    if not image_paths:
        print(f"No new images to index in {image_dir}")
        return 0

    siglip_batches = [
        image_paths[i : i + BATCH_SIZE] for i in range(0, len(image_paths), BATCH_SIZE)
    ]
    total_batches = len(siglip_batches)
    print(
        f"Found {len(image_paths)} images | {total_batches} SigLIP batches (size {BATCH_SIZE}), caption sub-batches of {CAPTION_BATCH_SIZE}"
    )

    # --- Opt 3: Async SigLIP prefetch with shared image loading ---
    prefetch_result = {"vectors": None, "paths": None, "siglip_ms": 0.0}
    prefetch_event = threading.Event()
    total_siglip_ms = 0.0
    total_florence_ms = 0.0
    ingest_start = time.perf_counter()
    meta_executor = ThreadPoolExecutor(max_workers=4)

    def prefetch_siglip(paths):
        t = time.perf_counter()
        prefetch_result["vectors"] = models.get_image_embeddings_batch(
            image_paths=paths
        )
        prefetch_result["paths"] = paths
        prefetch_result["siglip_ms"] = (time.perf_counter() - t) * 1000
        prefetch_event.set()

    def extract_meta_and_hashes(path):
        meta = extract_metadata(path)
        abs_path = os.path.abspath(path)
        return meta, compute_md5(abs_path), compute_phash(abs_path)

    prefetch_thread = threading.Thread(
        target=prefetch_siglip, args=(siglip_batches[0],)
    )
    prefetch_thread.start()

    for batch_idx, batch_paths in enumerate(tqdm(siglip_batches, desc="Batches")):
        prefetch_event.wait()
        vectors = prefetch_result["vectors"]
        total_siglip_ms += prefetch_result.get("siglip_ms", 0.0)
        prefetch_event.clear()

        if batch_idx + 1 < total_batches:
            next_thread = threading.Thread(
                target=prefetch_siglip, args=(siglip_batches[batch_idx + 1],)
            )
            next_thread.start()

        meta_futures = [
            meta_executor.submit(extract_meta_and_hashes, p) for p in batch_paths
        ]
        batch_images = AIModels.load_images(batch_paths, max_size=768)

        _florence_t = time.perf_counter()
        captions = []
        for k in range(0, len(batch_images), CAPTION_BATCH_SIZE):
            sub_images = batch_images[k : k + CAPTION_BATCH_SIZE]
            captions.extend(models.generate_captions_batch(images=sub_images))
        total_florence_ms += (time.perf_counter() - _florence_t) * 1000

        batch_data = []
        for j, path in enumerate(batch_paths):
            try:
                meta, file_md5, file_phash = meta_futures[j].result()
                filename = os.path.basename(path)
                year = None
                month = None
                day = None
                date_int = None
                try:
                    year = int(meta["timestamp"][:4])
                    month = int(meta["timestamp"][5:7])
                    day = int(meta["timestamp"][8:10])
                    date_int = year * 10000 + month * 100 + day
                except (ValueError, TypeError, IndexError):
                    pass

                caption = captions[j]
                scene_tags = extract_scene_tags(caption)
                caption_keywords = extract_caption_keywords(caption)
                if scene_tags:
                    caption_keywords = f"{caption_keywords} {scene_tags}".strip()

                record_id = f"{collection_id}/{filename}" if collection_id else filename
                batch_data.append(
                    {
                        "id": record_id,
                        "filename": filename,
                        "filepath": os.path.abspath(path),
                        "collection_id": collection_id,
                        "vector": vectors[j],
                        "caption": caption,
                        "caption_keywords": caption_keywords,
                        "md5": file_md5,
                        "phash": file_phash,
                        "timestamp": meta["timestamp"]
                        if meta["timestamp"] != "Unknown"
                        else None,
                        "camera": meta["camera"]
                        if meta["camera"] != "Unknown"
                        else None,
                        "resolution": meta["resolution"]
                        if meta["resolution"] != "Unknown"
                        else None,
                        "format": meta["format"]
                        if meta["format"] != "Unknown"
                        else None,
                        "orientation": meta["orientation"]
                        if meta["orientation"] != "Unknown"
                        else None,
                        "year": year,
                        "month": month,
                        "day": day,
                        "date_int": date_int,
                        "scene_tags": scene_tags if scene_tags else None,
                    }
                )
            except Exception as e:
                print(f"\n[ERROR] Failed to process {path}: {e}")

        if batch_data:
            try:
                db.upsert_batch(batch_data)
            except Exception as e:
                print(f"\n[DB ERROR] Failed to save batch: {e}")

        if progress_callback:
            done = min((batch_idx + 1) * BATCH_SIZE, len(image_paths))
            progress_callback(
                int(done / len(image_paths) * 100),
                f"Indexed {done}/{len(image_paths)} images",
            )

    meta_executor.shutdown(wait=False)
    _total_ms = (time.perf_counter() - ingest_start) * 1000
    metrics_store.log_ingestion(
        collection_id=collection_id or "unknown",
        total_images=len(image_paths),
        siglip_ms=total_siglip_ms,
        florence_ms=total_florence_ms,
        total_ms=_total_ms,
    )
    print("\n" + "=" * 50)
    print("INGESTION COMPLETE")
    print(f"Total Images Indexed: {len(image_paths)}")
    print(
        f"SigLIP: {total_siglip_ms:.0f}ms | Florence-2: {total_florence_ms:.0f}ms | Total: {_total_ms:.0f}ms"
    )
    print("=" * 50)
    return len(image_paths)


if __name__ == "__main__":
    run_ingestion()
