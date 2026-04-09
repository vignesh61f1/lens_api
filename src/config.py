import torch
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

SIGLIP_MODEL_ID = "google/siglip-base-patch16-224"
NARRATIVE_MODEL_ID = "microsoft/Florence-2-large"

BATCH_SIZE = 16
CAPTION_BATCH_SIZE = 4

# Qdrant
QDRANT_PATH = os.path.join(BASE_DIR, "data", "qdrant")
COLLECTIONS_DIR = os.path.join(BASE_DIR, "data", "collections")
QDRANT_COLLECTION = "image_index"
QDRANT_HOST = os.getenv("QDRANT_HOST", None)
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
