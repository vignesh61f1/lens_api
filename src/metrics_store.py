"""In-memory metrics store for search and ingestion telemetry.
Resets on server restart — suitable for demo / final project use.
"""
import threading
from collections import deque

_lock = threading.Lock()
_search_log: deque = deque(maxlen=500)
_ingestion_log: deque = deque(maxlen=50)

RELEVANCE_THRESHOLD = 1.95  # matches max_distance filter — all returned results are within threshold


def log_search(query: str, result_count: int, distances: list, latency_ms: float, filter_applied: bool):
    with _lock:
        _search_log.append({
            "query": query,
            "result_count": result_count,
            "distances": list(distances),
            "latency_ms": latency_ms,
            "filter_applied": filter_applied,
        })


def log_ingestion(collection_id: str, total_images: int, siglip_ms: float, florence_ms: float, total_ms: float):
    with _lock:
        _ingestion_log.append({
            "collection_id": collection_id,
            "total_images": total_images,
            "siglip_ms": siglip_ms,
            "florence_ms": florence_ms,
            "total_ms": total_ms,
        })


def get_search_stats() -> dict:
    with _lock:
        logs = list(_search_log)

    empty = {
        "total_queries": 0,
        "avg_latency_ms": 0.0,
        "avg_results_per_query": 0.0,
        "filter_usage_rate": 0.0,
        "precision_at_threshold": 0.0,
        "score_distribution": {
            "0.0-0.4": 0, "0.4-0.8": 0, "0.8-1.2": 0, "1.2-1.6": 0, "1.6-2.0": 0,
        },
    }
    if not logs:
        return empty

    total_queries = len(logs)
    avg_latency = sum(l["latency_ms"] for l in logs) / total_queries
    avg_results = sum(l["result_count"] for l in logs) / total_queries
    filter_rate = sum(1 for l in logs if l["filter_applied"]) / total_queries * 100

    all_distances = []
    for l in logs:
        all_distances.extend(l["distances"])

    buckets = {"0.0-0.4": 0, "0.4-0.8": 0, "0.8-1.2": 0, "1.2-1.6": 0, "1.6-2.0": 0}
    for d in all_distances:
        if d < 0.4:
            buckets["0.0-0.4"] += 1
        elif d < 0.8:
            buckets["0.4-0.8"] += 1
        elif d < 1.2:
            buckets["0.8-1.2"] += 1
        elif d < 1.6:
            buckets["1.2-1.6"] += 1
        else:
            buckets["1.6-2.0"] += 1

    relevant = sum(1 for d in all_distances if d <= RELEVANCE_THRESHOLD)
    precision = (relevant / len(all_distances) * 100) if all_distances else 0.0

    return {
        "total_queries": total_queries,
        "avg_latency_ms": round(avg_latency, 2),
        "avg_results_per_query": round(avg_results, 1),
        "filter_usage_rate": round(filter_rate, 1),
        "precision_at_threshold": round(precision, 1),
        "score_distribution": buckets,
    }


def get_ingestion_stats() -> dict:
    with _lock:
        logs = list(_ingestion_log)

    if not logs:
        return {
            "total_ingestions": 0,
            "avg_siglip_ms_per_image": 0.0,
            "avg_florence_ms_per_image": 0.0,
            "avg_throughput_img_per_sec": 0.0,
        }

    valid = [l for l in logs if l["total_images"] > 0]
    if not valid:
        return {
            "total_ingestions": len(logs),
            "avg_siglip_ms_per_image": 0.0,
            "avg_florence_ms_per_image": 0.0,
            "avg_throughput_img_per_sec": 0.0,
        }

    avg_siglip = sum(l["siglip_ms"] / l["total_images"] for l in valid) / len(valid)
    avg_florence = sum(l["florence_ms"] / l["total_images"] for l in valid) / len(valid)
    throughputs = [
        l["total_images"] / (l["total_ms"] / 1000)
        for l in valid if l["total_ms"] > 0
    ]
    avg_throughput = sum(throughputs) / len(throughputs) if throughputs else 0.0

    return {
        "total_ingestions": len(logs),
        "avg_siglip_ms_per_image": round(avg_siglip, 2),
        "avg_florence_ms_per_image": round(avg_florence, 2),
        "avg_throughput_img_per_sec": round(avg_throughput, 2),
    }
