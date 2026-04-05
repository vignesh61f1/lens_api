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
    prefetch_thread = threading.Thread(target=prefetch_siglip, args=(siglip_batches[0],))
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
        captions = []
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
                    "location": meta["location"],
                    "resolution": meta["resolution"],
                    "format": meta["format"],
                    "lens": meta["lens"],
                    "iso": meta["iso"],
                    "iso_num": iso_num,
                    "aperture": meta["aperture"],
                    "aperture_num": aperture_num,
                    "shutter_speed": meta["shutter_speed"],
                    "shutter_num": shutter_num,
                    "focal_length": meta["focal_length"],
                    "focal_length_num": focal_num,
                    "flash": meta["flash"],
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
    print(f"SigLIP: {_total_siglip_ms:.0f}ms | Florence-2: {_total_florence_ms:.0f}ms | Total: {_total_ms:.0f}ms")
    print("=" * 50)
    return len(image_paths)


if __name__ == "__main__":
    run_ingestion()
