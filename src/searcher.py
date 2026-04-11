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
            cam = rec.get("camera")
            if cam and cam != "Unknown":
                cl = cam.lower()
                self.known_cameras.add(cl)
                self.known_cameras.update(tok for tok in cl.split() if len(tok) >= 4)

        self.known_formats = set()
        for rec in records:
            fmt = rec.get("format")
            if fmt and fmt != "Unknown":
                self.known_formats.add(fmt.lower())

        self.known_years = set()
        for rec in records:
            ts = rec.get("year")
            if ts:
                self.known_years.add(str(ts))

        self.known_lenses = set()
        for rec in records:
            lens = rec.get("lens")
            if lens and lens != "Unknown":
                ll = lens.lower()
                self.known_lenses.add(ll)
                self.known_lenses.update(tok for tok in ll.split() if len(tok) >= 4)

        self.known_orientations = set()
        for rec in records:
            o = rec.get("orientation")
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

    def _expand_query_terms(self, query_text: str):
        try:
            from nltk.corpus import wordnet
        except ImportError:
            wordnet = None

        STOP_WORDS = {
            "a", "an", "the", "and", "or", "but", "if", "then", "of", "in", "on", "at", 
            "to", "for", "with", "about", "against", "between", "into", "through",
            "during", "before", "after", "above", "below", "to", "from", "up", "down",
            "in", "out", "on", "off", "over", "under", "again", "further", "then",
            "once", "here", "there", "when", "where", "why", "how", "all", "any", "both",
            "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
            "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will",
            "just", "don", "should", "now", "photo", "image", "find", "search", "show",
            "taken", "captured", "shot", "picture", "is", "are", "was", "were", "be",
            "been", "being", "have", "has", "had", "do", "does", "did", "this", "that"
        }
        
        tokens = re.split(r'[\s\W]+', query_text.lower())
        base_terms = set(t for t in tokens if len(t) >= 4 and t not in STOP_WORDS)
        expanded = set(base_terms)
        
        if wordnet:
            for term in base_terms:
                try:
                    for syn in wordnet.synsets(term):
                        for lemma in syn.lemma_names():
                            lw = lemma.lower().replace("_", " ")
                            for w in lw.split():
                                if len(w) >= 4 and w not in STOP_WORDS:
                                    expanded.add(w)
                except Exception:
                    pass
                    
        return expanded

    def _score_caption_keywords(self, expanded_terms: set, payload: dict) -> float:
        if not expanded_terms: return 0.0
        kw = payload.get("caption_keywords") or ""
        kw_words = set(kw.split())
        matches = len(expanded_terms & kw_words)
        return min(matches / max(len(expanded_terms), 1), 1.0)

    def _parse_query(self, query_text: str):
        hard_conditions = []
        soft_hints = {}
        q = query_text.lower()
        
        explicit_signals = ["only", "taken with", "shot with", "using a", "with my", "using"]
        is_explicit = any(s in q for s in explicit_signals)

        for pattern, cam in self._compiled_cameras:
            if pattern.search(q):
                if is_explicit:
                    hard_conditions.append(FieldCondition(key="camera", match=MatchText(text=cam)))
                else:
                    soft_hints["camera"] = cam
                break

        for pattern, fmt in self._compiled_formats:
            if pattern.search(q):
                hard_conditions.append(FieldCondition(key="format", match=MatchValue(value=fmt.upper())))
                break

        for pattern, year in self._compiled_years:
            if pattern.search(q):
                hard_conditions.append(FieldCondition(key="year", match=MatchValue(value=int(year))))
                break

        for pattern, lens in self._compiled_lenses:
            if pattern.search(q):
                if is_explicit:
                    hard_conditions.append(FieldCondition(key="lens", match=MatchText(text=lens)))
                else:
                    soft_hints["lens"] = lens
                break

        for keyword, orient_val in self.NATURAL_LANGUAGE_MAPS["orientation"].items():
            if re.search(r"\b" + re.escape(keyword) + r"\b", q):
                hard_conditions.append(FieldCondition(key="orientation", match=MatchValue(value=orient_val)))
                break

        for keyword, flash_val in self.NATURAL_LANGUAGE_MAPS["flash_keywords"].items():
            if keyword in q:
                hard_conditions.append(FieldCondition(key="flash", match=MatchValue(value=flash_val.capitalize())))
                break

        for keyword, (fmin, fmax) in self.NATURAL_LANGUAGE_MAPS["focal_range"].items():
            if keyword in q:
                r = Range(gte=fmin if fmin > 0 else None, lte=fmax if fmax < 9999 else None)
                hard_conditions.append(FieldCondition(key="focal_length_num", range=r))
                break

        for keyword, (imin, imax) in self.NATURAL_LANGUAGE_MAPS["iso_range"].items():
            if keyword in q:
                r = Range(gte=imin if imin > 0 else None, lte=imax if imax < 999999 else None)
                hard_conditions.append(FieldCondition(key="iso_num", range=r))
                break

        for keyword, (amin, amax) in self.NATURAL_LANGUAGE_MAPS["aperture_range"].items():
            if keyword in q:
                r = Range(gte=amin if amin > 0 else None, lte=amax if amax < 99 else None)
                hard_conditions.append(FieldCondition(key="aperture_num", range=r))
                break

        for keyword, min_shutter in self.NATURAL_LANGUAGE_MAPS["exposure"].items():
            if keyword in q:
                hard_conditions.append(FieldCondition(key="shutter_num", range=Range(gte=min_shutter)))
                break

        hard_filter = Filter(must=hard_conditions) if hard_conditions else None
        return hard_filter, soft_hints

    @lru_cache(maxsize=256)
    def _cached_text_embedding(self, query_text: str):
        return self.models.get_text_embedding(query_text)

    def search(self, query_text: str, limit: int = 20, collection_id: str = None):
        print(f"[SEARCH] '{query_text}'")
        vector = self._cached_text_embedding(query_text)
        hard_filter, soft_hints = self._parse_query(query_text)

        if collection_id:
            coll_condition = FieldCondition(key="collection_id", match=MatchValue(value=collection_id))
            if hard_filter and hard_filter.must:
                hard_filter = Filter(must=list(hard_filter.must) + [coll_condition])
            else:
                hard_filter = Filter(must=[coll_condition])

        if hard_filter:
            print(f"[FILTER] {hard_filter}")

        try:
            response = self.client.query_points(
                collection_name=QDRANT_COLLECTION,
                query=vector,
                query_filter=hard_filter,
                limit=limit * 3,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as e:
            print(f"[WARN] Filter failed, retrying without: {e}")
            response = self.client.query_points(
                collection_name=QDRANT_COLLECTION,
                query=vector,
                limit=limit * 3,
                with_payload=True,
                with_vectors=False,
            )
            hard_filter = None
            
        expanded_terms = self._expand_query_terms(query_text)

        results = []
        for h in response.points:
            siglip_score = h.score
            keyword_score = self._score_caption_keywords(expanded_terms, h.payload)
            
            soft_bonus = 0.0
            if soft_hints:
                c = h.payload.get("camera", "").lower() if h.payload.get("camera") else ""
                l = h.payload.get("lens", "").lower() if h.payload.get("lens") else ""
                if "camera" in soft_hints and soft_hints["camera"] in c:
                    soft_bonus += 0.05
                if "lens" in soft_hints and soft_hints["lens"] in l:
                    soft_bonus += 0.05
                    
            combined = siglip_score * 0.65 + keyword_score * 0.25 + soft_bonus * 0.10
            _dist = round(2 * (1 - combined), 6)
            results.append({"_distance": _dist, "_combined": combined, **h.payload})
            
        results.sort(key=lambda x: x["_combined"], reverse=True)
        results = results[:limit]
        
        filter_str = str(hard_filter) if hard_filter else None
        return results, filter_str
