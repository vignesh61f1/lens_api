import re
from functools import lru_cache
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchText, Range
from src.models import AIModels
from src.database import VectorDB
from src.config import QDRANT_COLLECTION


class HybridSearcher:
    def __init__(self, models: AIModels, db: VectorDB):
        self.models = models
        self.client = db.get_client()
        self._build_dynamic_vocabulary()

    def _build_dynamic_vocabulary(self):
        print("Building dynamic vocabulary from Qdrant...")

        records = []
        offset = None
        while True:
            result, offset = self.client.scroll(
                collection_name=QDRANT_COLLECTION,
                with_payload=True,
                with_vectors=False,
                limit=1000,
                offset=offset,
            )
            records.extend([p.payload for p in result])
            if offset is None:
                break

        self.known_cameras = set()
        for rec in records:
            cam = rec.get("camera", "Unknown")
            if cam and cam != "Unknown":
                cl = cam.lower()
                self.known_cameras.add(cl)
                self.known_cameras.update(cl.split())

        self.known_formats = set()
        for rec in records:
            fmt = rec.get("format", "Unknown")
            if fmt and fmt != "Unknown":
                self.known_formats.add(fmt.lower())

        self.known_years = set()
        for rec in records:
            ts = rec.get("year")
            if ts:
                self.known_years.add(str(ts))

        self.known_lenses = set()
        for rec in records:
            lens = rec.get("lens", "Unknown")
            if lens and lens != "Unknown":
                ll = lens.lower()
                self.known_lenses.add(ll)
                self.known_lenses.update(ll.split())

        self.known_orientations = set()
        for rec in records:
            o = rec.get("orientation", "Unknown")
            if o and o != "Unknown":
                self.known_orientations.add(o.lower())

        print(f"  {len(self.known_cameras)} camera terms | {len(self.known_lenses)} lens terms | {len(self.known_years)} years")

        self._compiled_cameras = [
            (re.compile(r"\b" + re.escape(c) + r"\b"), c)
            for c in sorted(self.known_cameras, key=len, reverse=True)
        ]
        self._compiled_lenses = [
            (re.compile(r"\b" + re.escape(l) + r"\b"), l)
            for l in sorted(self.known_lenses, key=len, reverse=True)
        ]
        self._compiled_years = [
            (re.compile(r"\b" + re.escape(y) + r"\b"), y)
            for y in self.known_years
        ]
        self._compiled_formats = [
            (re.compile(r"\b" + re.escape(f) + r"\b"), f)
            for f in self.known_formats
        ]

    NATURAL_LANGUAGE_MAPS = {
        "orientation": {
            "portrait": "Portrait",
            "vertical": "Portrait",
            "landscape": "Landscape",
            "horizontal": "Landscape",
            "square": "Square",
        },
        "focal_range": {
            "wide angle": (0, 35),
            "wide": (0, 35),
            "ultrawide": (0, 24),
            "telephoto": (85, 9999),
            "zoom": (85, 9999),
            "macro": (0, 105),
        },
        "iso_range": {
            "low light": (1600, 999999),
            "night": (1600, 999999),
            "high iso": (3200, 999999),
            "low iso": (0, 400),
        },
        "aperture_range": {
            "bokeh": (0, 2.8),
            "blurry background": (0, 2.8),
            "shallow depth": (0, 2.8),
            "sharp": (8, 99),
        },
        "flash_keywords": {
            "no flash": "off",
            "without flash": "off",
            "natural light": "off",
            "flash": "on",
        },
        "exposure": {
            "long exposure": 1.0,
        },
    }

    def _parse_query(self, query_text: str):
        conditions = []
        q = query_text.lower()

        for pattern, cam in self._compiled_cameras:
            if pattern.search(q):
                conditions.append(FieldCondition(key="camera", match=MatchText(text=cam)))
                break

        for pattern, fmt in self._compiled_formats:
            if pattern.search(q):
                conditions.append(FieldCondition(key="format", match=MatchValue(value=fmt.upper())))
                break

        for pattern, year in self._compiled_years:
            if pattern.search(q):
                conditions.append(FieldCondition(key="year", match=MatchValue(value=int(year))))
                break

        for pattern, lens in self._compiled_lenses:
            if pattern.search(q):
                conditions.append(FieldCondition(key="lens", match=MatchText(text=lens)))
                break

        for keyword, orient_val in self.NATURAL_LANGUAGE_MAPS["orientation"].items():
            if re.search(r"\b" + re.escape(keyword) + r"\b", q):
                conditions.append(FieldCondition(key="orientation", match=MatchValue(value=orient_val)))
                break

        for keyword, flash_val in self.NATURAL_LANGUAGE_MAPS["flash_keywords"].items():
            if keyword in q:
                conditions.append(FieldCondition(key="flash", match=MatchValue(value=flash_val.capitalize())))
                break

        for keyword, (fmin, fmax) in self.NATURAL_LANGUAGE_MAPS["focal_range"].items():
            if keyword in q:
                r = Range(gte=fmin if fmin > 0 else None, lte=fmax if fmax < 9999 else None)
                conditions.append(FieldCondition(key="focal_length_num", range=r))
                break

        for keyword, (imin, imax) in self.NATURAL_LANGUAGE_MAPS["iso_range"].items():
            if keyword in q:
                r = Range(gte=imin if imin > 0 else None, lte=imax if imax < 999999 else None)
                conditions.append(FieldCondition(key="iso_num", range=r))
                break

        for keyword, (amin, amax) in self.NATURAL_LANGUAGE_MAPS["aperture_range"].items():
            if keyword in q:
                r = Range(gte=amin if amin > 0 else None, lte=amax if amax < 99 else None)
                conditions.append(FieldCondition(key="aperture_num", range=r))
                break

        for keyword, min_shutter in self.NATURAL_LANGUAGE_MAPS["exposure"].items():
            if keyword in q:
                conditions.append(FieldCondition(key="shutter_num", range=Range(gte=min_shutter)))
                break

        return Filter(must=conditions) if conditions else None

    @lru_cache(maxsize=256)
    def _cached_text_embedding(self, query_text: str):
        return self.models.get_text_embedding(query_text)

    def search(self, query_text: str, limit: int = 20):
        print(f"[SEARCH] '{query_text}'")
        vector = self._cached_text_embedding(query_text)
        filter_ = self._parse_query(query_text)

        if filter_:
            print(f"[FILTER] {filter_}")

        try:
            response = self.client.query_points(
                collection_name=QDRANT_COLLECTION,
                query=vector,
                query_filter=filter_,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as e:
            print(f"[WARN] Filter failed, retrying without: {e}")
            response = self.client.query_points(
                collection_name=QDRANT_COLLECTION,
                query=vector,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
            filter_ = None

        results = [{"_distance": round(2 * (1 - h.score), 6), **h.payload} for h in response.points]
        results.sort(key=lambda x: x["_distance"])
        filter_str = str(filter_) if filter_ else None
        return results, filter_str
