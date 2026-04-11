import os
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    TextIndexParams, TokenizerType, PayloadSchemaType,
)
from src.config import QDRANT_PATH, QDRANT_COLLECTION, QDRANT_HOST, QDRANT_PORT


def filename_to_point_id(filename: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, filename))


class VectorDB:
    def __init__(self):
        os.makedirs(QDRANT_PATH, exist_ok=True)
        if QDRANT_HOST:
            self.client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
        else:
            self.client = QdrantClient(path=QDRANT_PATH)
        self._init_collection()

    def _init_collection(self):
        existing = {c.name for c in self.client.get_collections().collections}
        if QDRANT_COLLECTION not in existing:
            self.client.create_collection(
                collection_name=QDRANT_COLLECTION,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE),
            )
            print(f"Created Qdrant collection: '{QDRANT_COLLECTION}'")
        else:
            print(f"Opened Qdrant collection: '{QDRANT_COLLECTION}'")
        self._migrate_indexes()

    def _migrate_indexes(self):
        _KEYWORD_INDEXES = ["orientation", "flash", "format"]
        _TEXT_INDEXES = ["camera", "lens", "caption_keywords", "scene_tags", "filename"]
        _INTEGER_INDEXES = ["year", "month", "day", "date_int"]
        _FLOAT_INDEXES = ["iso_num", "aperture_num", "shutter_num", "focal_length_num"]

        for field in _KEYWORD_INDEXES:
            try:
                self.client.create_payload_index(QDRANT_COLLECTION, field, field_schema=PayloadSchemaType.KEYWORD)
            except Exception: pass

        for field in _TEXT_INDEXES:
            try:
                self.client.create_payload_index(
                    QDRANT_COLLECTION, field,
                    field_schema=TextIndexParams(type="text", tokenizer=TokenizerType.WORD, lowercase=True)
                )
            except Exception: pass
            
        for field in _INTEGER_INDEXES:
            try:
                self.client.create_payload_index(QDRANT_COLLECTION, field, field_schema=PayloadSchemaType.INTEGER)
            except Exception: pass

        for field in _FLOAT_INDEXES:
            try:
                self.client.create_payload_index(QDRANT_COLLECTION, field, field_schema=PayloadSchemaType.FLOAT)
            except Exception: pass

    def upsert_batch(self, batch_data: list):
        points = [
            PointStruct(
                id=filename_to_point_id(r["id"]),
                vector=r["vector"],
                payload={k: v for k, v in r.items() if k != "vector"},
            )
            for r in batch_data
        ]
        self.client.upsert(collection_name=QDRANT_COLLECTION, points=points)

    def get_client(self) -> QdrantClient:
        return self.client
