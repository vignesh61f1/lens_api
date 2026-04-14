import re
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache
from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchText, Range
from src.models import AIModels
from src.database import VectorDB
from src.config import QDRANT_COLLECTION


class HybridSearcher:
    def __init__(self, models: AIModels, db: VectorDB):
        self.models = models
        self.client = db.get_client()
        self.build_dynamic_vocabulary()

    def build_dynamic_vocabulary(self):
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

        cooccurrence = defaultdict(lambda: defaultdict(int))
        for rec in records:
            tags = (rec.get("scene_tags") or "").split()
            for i, word_a in enumerate(tags):
                for word_b in tags[i + 1 :]:
                    if word_a != word_b:
                        cooccurrence[word_a][word_b] += 1
                        cooccurrence[word_b][word_a] += 1

        # Keep only partners that co-occur in at least 2 images
        MIN_COOCCUR = 2
        self.dynamic_synonyms = {}
        for word, partners in cooccurrence.items():
            related = [p for p, count in partners.items() if count >= MIN_COOCCUR]
            if related:
                self.dynamic_synonyms[word] = related

        print(
            f"  {len(self.known_cameras)} camera terms | {len(self.known_lenses)} lens terms | {len(self.known_years)} years"
        )
        print(
            f"  {len(self.dynamic_synonyms)} dynamic synonym groups built from scene_tags"
        )

        self.compiled_cameras = [
            (re.compile(r"\b" + re.escape(c) + r"\b"), c)
            for c in sorted(self.known_cameras, key=len, reverse=True)
        ]
        self._compiled_lenses = [
            (re.compile(r"\b" + re.escape(l) + r"\b"), l)
            for l in sorted(self.known_lenses, key=len, reverse=True)
        ]
        self._compiled_years = [
            (re.compile(r"\b" + re.escape(y) + r"\b"), y) for y in self.known_years
        ]
        self._compiled_formats = [
            (re.compile(r"\b" + re.escape(f) + r"\b"), f) for f in self.known_formats
        ]

    MONTH_MAP = {
    "january": 1,   "jan": 1,
    "february": 2,  "feb": 2,
    "march": 3,     "mar": 3,
    "april": 4,     "apr": 4,
    "may": 5,
    "june": 6,      "jun": 6,
    "july": 7,      "jul": 7,
    "august": 8,    "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10,  "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

    SEASON_MAP = {
    "spring": (3, 5),
    "summer": (6, 8),
    "fall": (9, 11),
    "autumn": (9, 11),
    "winter": (12, 2),
}

    NATURAL_LANGUAGE_MAPS = {
        "orientation": {
            "portrait": "Portrait",
            "vertical": "Portrait",
            "landscape": "Landscape",
            "horizontal": "Landscape",
            "square": "Square",
        }
    }

    def expand_query_terms(self, query_text: str):  # noqa: C901
        """Expand user query into a broader set of search terms.

        Uses fully dynamic co-occurrence synonyms learned from actual
        scene_tags data in Qdrant.  No hardcoded dictionaries — if
        'spaceship' and 'stars' co-occur in 2+ images, searching
        'spaceship' auto-expands to include 'stars'.
        """
        try:
            from nltk.corpus import wordnet
        except ImportError:
            wordnet = None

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

        tokens = re.split(r"[\s\W]+", query_text.lower())
        base_terms = set(t for t in tokens if len(t) >= 2 and t not in STOP_WORDS)
        expanded = set(base_terms)

        for term in list(base_terms):
            if term in self.dynamic_synonyms:
                for dyn in self.dynamic_synonyms[term]:
                    if dyn not in STOP_WORDS:
                        expanded.add(dyn)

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
        """Score keyword overlap between expanded query terms and stored keywords.

        Checks both `caption_keywords` (keywords + merged scene tags) and
        the raw `scene_tags` field for matches, since dynamic scene tags
        may contain additional unique descriptive terms.
        """
        if not expanded_terms:
            return 0.0
        kw = payload.get("caption_keywords") or ""
        st = payload.get("scene_tags") or ""
        all_words = set(kw.split()) | set(st.split())
        matches = len(expanded_terms & all_words)
        return min(matches / max(min(len(expanded_terms), 3), 1), 1.0)

    def parse_relative_dates(self, q: str):
        today = date.today()

        def _to_int(d):
            return d.year * 10000 + d.month * 100 + d.day

        if "today" in q:
            v = _to_int(today)
            return FieldCondition(key="date_int", match=MatchValue(value=v))

        if "yesterday" in q:
            v = _to_int(today - timedelta(days=1))
            return FieldCondition(key="date_int", match=MatchValue(value=v))

        m = re.search(r"(\d+)\s*days?\s*ago", q)
        if m:
            d = today - timedelta(days=int(m.group(1)))
            return FieldCondition(key="date_int", match=MatchValue(value=_to_int(d)))

        if "last week" in q or "past week" in q:
            return FieldCondition(
                key="date_int",
                range=Range(gte=_to_int(today - timedelta(days=7)), lte=_to_int(today)),
            )

        if "this week" in q:
            start = today - timedelta(days=today.weekday())
            return FieldCondition(
                key="date_int", range=Range(gte=_to_int(start), lte=_to_int(today))
            )

        m = re.search(r"last\s+(\d+)\s*days?", q)
        if m:
            return FieldCondition(
                key="date_int",
                range=Range(
                    gte=_to_int(today - timedelta(days=int(m.group(1)))),
                    lte=_to_int(today),
                ),
            )

        m = re.search(r"last\s+(\d+)\s*weeks?", q)
        if m:
            return FieldCondition(
                key="date_int",
                range=Range(
                    gte=_to_int(today - timedelta(weeks=int(m.group(1)))),
                    lte=_to_int(today),
                ),
            )

        m = re.search(r"last\s+(\d+)\s*months?", q)
        if m:
            months_back = int(m.group(1))
            y = today.year
            mo = today.month - months_back
            while mo <= 0:
                mo += 12
                y -= 1
            start = date(y, mo, 1)
            return FieldCondition(
                key="date_int", range=Range(gte=_to_int(start), lte=_to_int(today))
            )

        if "this month" in q:
            start = date(today.year, today.month, 1)
            return FieldCondition(
                key="date_int", range=Range(gte=_to_int(start), lte=_to_int(today))
            )

        if "last month" in q:
            y = today.year
            mo = today.month - 1
            if mo == 0:
                mo = 12
                y -= 1
            start = date(y, mo, 1)
            end = date(today.year, today.month, 1) - timedelta(days=1)
            return FieldCondition(
                key="date_int", range=Range(gte=_to_int(start), lte=_to_int(end))
            )

        if "this year" in q:
            start = date(today.year, 1, 1)
            return FieldCondition(
                key="date_int", range=Range(gte=_to_int(start), lte=_to_int(today))
            )

        if "last year" in q:
            start = date(today.year - 1, 1, 1)
            end = date(today.year - 1, 12, 31)
            return FieldCondition(
                key="date_int", range=Range(gte=_to_int(start), lte=_to_int(end))
            )

        if re.search(r"\brecent\b|\blatest\b", q):
            return FieldCondition(
                key="date_int",
                range=Range(
                    gte=_to_int(today - timedelta(days=30)), lte=_to_int(today)
                ),
            )

        month_names = list(self.MONTH_MAP.keys())
        m = re.search(r"between\s+(\w+)\s+(?:and|to|-)\s+(\w+)", q)
        if not m:
            m = re.search(r"(\w+)\s+to\s+(\w+)", q)
        if m:
            m1 = self.MONTH_MAP.get(m.group(1).lower())
            m2 = self.MONTH_MAP.get(m.group(2).lower())
            if m1 and m2:
                return FieldCondition(
                    key="month", range=Range(gte=min(m1, m2), lte=max(m1, m2))
                )

        return None

    def parse_query(self, query_text: str):
        hard_conditions = []
        soft_hints = {}
        q = query_text.lower()

        explicit_signals = [
            "only",
            "taken with",
            "shot with",
            "using a",
            "with my",
            "using",
        ]
        is_explicit = any(s in q for s in explicit_signals)

        for pattern, cam in self.compiled_cameras:
            if pattern.search(q):
                if is_explicit:
                    hard_conditions.append(
                        FieldCondition(key="camera", match=MatchText(text=cam))
                    )
                else:
                    soft_hints["camera"] = cam
                break

        for pattern, fmt in self._compiled_formats:
            if pattern.search(q):
                hard_conditions.append(
                    FieldCondition(key="format", match=MatchValue(value=fmt.upper()))
                )
                break

        for pattern, year in self._compiled_years:
            if pattern.search(q):
                hard_conditions.append(
                    FieldCondition(key="year", match=MatchValue(value=int(year)))
                )
                break

        for pattern, lens in self._compiled_lenses:
            if pattern.search(q):
                if is_explicit:
                    hard_conditions.append(
                        FieldCondition(key="lens", match=MatchText(text=lens))
                    )
                else:
                    soft_hints["lens"] = lens
                break

        for keyword, orient_val in self.NATURAL_LANGUAGE_MAPS["orientation"].items():
            if re.search(r"\b" + re.escape(keyword) + r"\b", q):
                hard_conditions.append(
                    FieldCondition(
                        key="orientation", match=MatchValue(value=orient_val)
                    )
                )
                break

        date_filter = self.parse_relative_dates(q)
        if date_filter:
            hard_conditions.append(date_filter)

        if not date_filter:
            for month_name, month_num in self.MONTH_MAP.items():
                if re.search(r"\b" + re.escape(month_name) + r"\b", q):
                    hard_conditions.append(
                        FieldCondition(key="month", match=MatchValue(value=month_num))
                    )
                    break

        season_filter = None
        month_matched = date_filter or any(
            re.search(r"\b" + re.escape(m) + r"\b", q) for m in self.MONTH_MAP
        )
        if not month_matched:
            for season_name, (start_m, end_m) in self.SEASON_MAP.items():
                if re.search(r"\b" + re.escape(season_name) + r"\b", q):
                    if start_m <= end_m:
                        hard_conditions.append(
                            FieldCondition(
                                key="month", range=Range(gte=start_m, lte=end_m)
                            )
                        )
                    else:
                        season_filter = Filter(
                            should=[
                                FieldCondition(key="month", match=MatchValue(value=m))
                                for m in [start_m, 1, end_m]
                            ]
                        )
                    break

        if hard_conditions and season_filter:
            hard_filter = Filter(must=hard_conditions + [season_filter])
        elif hard_conditions:
            hard_filter = Filter(must=hard_conditions)
        elif season_filter:
            hard_filter = season_filter
        else:
            hard_filter = None
        return hard_filter, soft_hints

    @lru_cache(maxsize=256)
    def cached_text_embedding(self, query_text: str):
        return self.models.get_text_embedding(query_text)

    def adaptive_cutoff(self, results):
        if len(results) < 3:
            return results

        distances = [r["_distance"] for r in results]

        # 1. Baseline from top results — defines what "relevant" looks like
        baseline_n = max(5, len(distances) // 5)  # top 20%, at least 5
        baseline = distances[:baseline_n]
        base_mean = sum(baseline) / len(baseline)
        base_var = sum((d - base_mean) ** 2 for d in baseline) / len(baseline)
        base_std = max(base_var**0.5, 0.01)  # floor to avoid zero-std edge case

        # 2. Statistical cutoff: results beyond baseline_mean + 2*baseline_std are irrelevant
        stat_threshold = base_mean + 2.0 * base_std
        stat_cut = next(
            (i for i, d in enumerate(distances) if d > stat_threshold), len(results)
        )

        # 3. Gap detection: find largest relative jump (gap / base_std)
        #    Only consider gaps after at least 3 results
        max_gap_ratio = 0
        gap_cut = len(results)
        for i in range(3, len(results)):
            gap = distances[i] - distances[i - 1]
            gap_ratio = gap / base_std
            if (
                gap_ratio > max_gap_ratio and gap_ratio > 1.5
            ):  # gap > 1.5 std deviations
                max_gap_ratio = gap_ratio
                gap_cut = i

        # 4. Take the tighter of the two cuts
        cut_idx = min(stat_cut, gap_cut)
        cut_idx = max(cut_idx, 3)  # always at least 3 results

        return results[:cut_idx]

    def search(self, query_text: str, limit: int = 50, collection_id: str = None):
        print(f"[SEARCH] '{query_text}'")
        vector = self.cached_text_embedding(query_text)
        hard_filter, soft_hints = self.parse_query(query_text)

        if collection_id:
            coll_condition = FieldCondition(
                key="collection_id", match=MatchValue(value=collection_id)
            )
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
                limit=limit * 5,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as e:
            print(f"[WARN] Filter failed, retrying without: {e}")
            response = self.client.query_points(
                collection_name=QDRANT_COLLECTION,
                query=vector,
                limit=limit * 5,
                with_payload=True,
                with_vectors=False,
            )
            hard_filter = None

        expanded_terms = self.expand_query_terms(query_text)

        results = []
        for h in response.points:
            siglip_score = h.score
            keyword_score = self._score_caption_keywords(expanded_terms, h.payload)

            soft_bonus = 0.0
            if soft_hints:
                c = (
                    h.payload.get("camera", "").lower()
                    if h.payload.get("camera")
                    else ""
                )
                l = h.payload.get("lens", "").lower() if h.payload.get("lens") else ""
                if "camera" in soft_hints and soft_hints["camera"] in c:
                    soft_bonus += 0.05
                if "lens" in soft_hints and soft_hints["lens"] in l:
                    soft_bonus += 0.05

            combined = siglip_score * 0.55 + keyword_score * 0.35 + soft_bonus * 0.10
            _dist = round(2 * (1 - combined), 6)
            results.append({"_distance": _dist, "_combined": combined, **h.payload})

        results.sort(key=lambda x: x["_combined"], reverse=True)

        results = self.adaptive_cutoff(results)
        results = results[:limit]

        filter_str = str(hard_filter) if hard_filter else None
        return results, filter_str
