import os
import glob
import time
import threading
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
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
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "then",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "with",
    "about",
    "against",
    "between",
    "into",
    "through",
    "during",
    "before",
    "after",
    "above",
    "below",
    "to",
    "from",
    "up",
    "down",
    "in",
    "out",
    "on",
    "off",
    "over",
    "under",
    "again",
    "further",
    "then",
    "once",
    "here",
    "there",
    "when",
    "where",
    "why",
    "how",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "no",
    "nor",
    "not",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "s",
    "t",
    "can",
    "will",
    "just",
    "don",
    "should",
    "now",
    "photo",
    "image",
    "find",
    "search",
    "show",
    "taken",
    "captured",
    "shot",
    "picture",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "this",
    "that",
    "these",
    "those",
    "i",
    "me",
    "my",
    "myself",
    "we",
    "our",
    "ours",
    "ourselves",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
    "he",
    "him",
    "his",
    "she",
    "her",
    "hers",
    "it",
    "its",
    "they",
    "them",
    "their",
}


def _compute_md5(path: str) -> str:
    md5 = hashlib.md5()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                md5.update(chunk)
    except Exception:
        pass
    return md5.hexdigest()


def _compute_phash(path: str) -> str:
    if not imagehash:
        return None
    try:
        return str(imagehash.phash(Image.open(path)))
    except Exception:
        return None


def _phash_hamming(a: str, b: str) -> int:
    try:
        int_a = int(a, 16)
        int_b = int(b, 16)
        return bin(int_a ^ int_b).count("1")
    except (TypeError, ValueError):
        return 999


def _extract_caption_keywords(caption: str) -> str:
    tokens = re.split(r"[\s\W]+", caption.lower())
    valid = []
    for t in tokens:
        if len(t) >= 4 and t not in STOP_WORDS:
            if t not in valid:
                valid.append(t)
    return " ".join(valid)


def _parse_gps_coord(coord, ref):
    """Convert GPS EXIF coordinate to decimal degrees."""
    try:
        degrees = float(coord[0])
        minutes = float(coord[1])
        seconds = float(coord[2])
        decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
        if ref in ("S", "W"):
            decimal = -decimal
        return round(decimal, 6)
    except Exception:
        return None


def extract_metadata(image_path):
    metadata = {
        "timestamp": "Unknown",
        "camera": "Unknown",
        "location": "Unknown",
        "resolution": "Unknown",
        "format": "Unknown",
        "lens": "Unknown",
        "iso": "Unknown",
        "aperture": "Unknown",
        "shutter_speed": "Unknown",
        "focal_length": "Unknown",
        "flash": "Unknown",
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

                    elif tag_name == "ISOSpeedRatings":
                        metadata["iso"] = str(value)

                    elif tag_name == "FNumber":
                        try:
                            f_val = float(value)
                            metadata["aperture"] = f"f/{f_val:.1f}"
                        except (TypeError, ValueError):
                            metadata["aperture"] = str(value)

                    elif tag_name == "ExposureTime":
                        try:
                            exp = float(value)
                            if exp >= 1:
                                metadata["shutter_speed"] = f"{exp:.1f}s"
                            else:
                                metadata["shutter_speed"] = f"1/{int(1 / exp)}s"
                        except (TypeError, ValueError, ZeroDivisionError):
                            metadata["shutter_speed"] = str(value)

                    elif tag_name == "FocalLength":
                        try:
                            metadata["focal_length"] = f"{float(value):.0f}mm"
                        except (TypeError, ValueError):
                            metadata["focal_length"] = str(value)

                    elif tag_name == "Flash":
                        try:
                            flash_val = int(value)
                            # Bit 0 of flash value indicates if flash fired
                            metadata["flash"] = "On" if (flash_val & 1) else "Off"
                        except (TypeError, ValueError):
                            metadata["flash"] = str(value)

                    elif tag_name == "GPSInfo":
                        try:
                            gps_data = {}
                            for gps_tag_id, gps_val in value.items():
                                gps_tag = GPSTAGS.get(gps_tag_id, gps_tag_id)
                                gps_data[gps_tag] = gps_val

                            lat = _parse_gps_coord(
                                gps_data.get("GPSLatitude"),
                                gps_data.get("GPSLatitudeRef", "N"),
                            )
                            lng = _parse_gps_coord(
                                gps_data.get("GPSLongitude"),
                                gps_data.get("GPSLongitudeRef", "E"),
                            )
                            if lat and lng:
                                metadata["location"] = f"{lat}, {lng}"
                            else:
                                metadata["location"] = "GPS Coordinates Embedded"
                        except Exception:
                            metadata["location"] = "GPS Coordinates Embedded"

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

    # Split into SigLIP batches (large) then caption sub-batches (small)
    siglip_batches = [
        image_paths[i : i + BATCH_SIZE] for i in range(0, len(image_paths), BATCH_SIZE)
    ]
    total_batches = len(siglip_batches)
    print(
        f"Found {len(image_paths)} images | {total_batches} SigLIP batches (size {BATCH_SIZE}), caption sub-batches of {CAPTION_BATCH_SIZE}"
    )

    # --- Opt 3: Async SigLIP prefetch ---
    # Pre-compute vectors for batch N+1 while Florence-2 processes batch N
    prefetch_result = {"vectors": None, "paths": None, "siglip_ms": 0.0}
    prefetch_event = threading.Event()
    _total_siglip_ms = 0.0
    _total_florence_ms = 0.0
    _ingest_start = time.perf_counter()

    def prefetch_siglip(paths):
        _t = time.perf_counter()
        prefetch_result["vectors"] = models.get_image_embeddings_batch(paths)
        prefetch_result["paths"] = paths
        prefetch_result["siglip_ms"] = (time.perf_counter() - _t) * 1000
        prefetch_event.set()

    # Kick off first batch immediately
    prefetch_thread = threading.Thread(
        target=prefetch_siglip, args=(siglip_batches[0],)
    )
    prefetch_thread.start()

    # 3. Process and Insert
    for batch_idx, batch_paths in enumerate(tqdm(siglip_batches, desc="Batches")):
        # Wait for prefetched vectors for this batch
        prefetch_event.wait()
        vectors = prefetch_result["vectors"]
        _total_siglip_ms += prefetch_result.get("siglip_ms", 0.0)
        prefetch_event.clear()

        # Kick off SigLIP for next batch immediately (async)
        if batch_idx + 1 < total_batches:
            next_thread = threading.Thread(
                target=prefetch_siglip, args=(siglip_batches[batch_idx + 1],)
            )
            next_thread.start()

        # --- Opt 1: Florence-2 batched captioning ---
        _florence_t = time.perf_counter()
        captions = []  # list of caption strings
        for k in range(0, len(batch_paths), CAPTION_BATCH_SIZE):
            sub_batch = batch_paths[k : k + CAPTION_BATCH_SIZE]
            captions.extend(models.generate_captions_batch(sub_batch))
        _total_florence_ms += (time.perf_counter() - _florence_t) * 1000

        # Build records
        batch_data = []
        for j, path in enumerate(batch_paths):
            try:
                meta = extract_metadata(path)
                filename = os.path.basename(path)

                # Numeric fields for Qdrant range filters
                iso_num = None
                try:
                    iso_num = int(meta["iso"])
                except (ValueError, TypeError):
                    pass

                aperture_num = None
                try:
                    aperture_num = float(meta["aperture"].replace("f/", ""))
                except (ValueError, TypeError, AttributeError):
                    pass

                focal_num = None
                try:
                    focal_num = float(meta["focal_length"].replace("mm", ""))
                except (ValueError, TypeError, AttributeError):
                    pass

                shutter_num = None
                try:
                    s = meta["shutter_speed"]
                    if s.endswith("s") and "/" in s:
                        parts = s[:-1].split("/")
                        shutter_num = float(parts[0]) / float(parts[1])
                    elif s.endswith("s"):
                        shutter_num = float(s[:-1])
                except (ValueError, TypeError, AttributeError):
                    pass

                year = None
                try:
                    year = int(meta["timestamp"][:4])
                except (ValueError, TypeError):
                    pass

                caption = captions[j]
                caption_keywords = _extract_caption_keywords(caption)
                file_md5 = _compute_md5(os.path.abspath(path))
                file_phash = _compute_phash(os.path.abspath(path))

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
                        "location": meta["location"]
                        if meta["location"] != "Unknown"
                        else None,
                        "resolution": meta["resolution"]
                        if meta["resolution"] != "Unknown"
                        else None,
                        "format": meta["format"]
                        if meta["format"] != "Unknown"
                        else None,
                        "lens": meta["lens"] if meta["lens"] != "Unknown" else None,
                        "iso": meta["iso"] if meta["iso"] != "Unknown" else None,
                        "iso_num": iso_num,
                        "aperture": meta["aperture"]
                        if meta["aperture"] != "Unknown"
                        else None,
                        "aperture_num": aperture_num,
                        "shutter_speed": meta["shutter_speed"]
                        if meta["shutter_speed"] != "Unknown"
                        else None,
                        "shutter_num": shutter_num,
                        "focal_length": meta["focal_length"]
                        if meta["focal_length"] != "Unknown"
                        else None,
                        "focal_length_num": focal_num,
                        "flash": meta["flash"] if meta["flash"] != "Unknown" else None,
                        "orientation": meta["orientation"]
                        if meta["orientation"] != "Unknown"
                        else None,
                        "year": year,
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

    _total_ms = (time.perf_counter() - _ingest_start) * 1000
    metrics_store.log_ingestion(
        collection_id=collection_id or "unknown",
        total_images=len(image_paths),
        siglip_ms=_total_siglip_ms,
        florence_ms=_total_florence_ms,
        total_ms=_total_ms,
    )
    print("\n" + "=" * 50)
    print("INGESTION COMPLETE")
    print(f"Total Images Indexed: {len(image_paths)}")
    print(
        f"SigLIP: {_total_siglip_ms:.0f}ms | Florence-2: {_total_florence_ms:.0f}ms | Total: {_total_ms:.0f}ms"
    )
    print("=" * 50)
    return len(image_paths)


if __name__ == "__main__":
    run_ingestion()
