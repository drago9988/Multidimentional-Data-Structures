import glob
import os
import re
import time
import zlib
import random
from collections import defaultdict
import numpy as np
import pandas as pd

try:
    from nltk.stem import SnowballStemmer
    _stemmer = SnowballStemmer("english")
except ImportError:
    _stemmer = None

MERSENNE_PRIME = (1 << 31) - 1  # 2^31 - 1, 31-bit prime number for universal hashing

_HTML_RE = re.compile(r"<[^>]+>")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def load_filtered_ids(pattern: str) -> dict[str, set[int]]:
    """
    Loads all exported IDs into a dictionary of sets in the form:
    {method_name: {id1, id2, ...}}
    """
    filtered_sets: dict[str, set[int]] = {}
    for file in sorted(glob.glob(pattern)):
        tree_name = os.path.splitext(os.path.basename(file))[0].replace("filtered_", "")
        df = pd.read_csv(file)
        filtered_sets[tree_name] = set(df["Id"].astype(int))
    return filtered_sets


def load_text_reviews(csv_path: str) -> dict[int, str]:
    """
    Loads cleaned & stemmed text reviews from CSV file into a {Id: text} lookup dictionary.
    """
    df = pd.read_csv(csv_path)
    text_col = [c for c in df.columns if c != "Id"][0]
    df[text_col] = df[text_col].fillna("").astype(str)
    return dict(zip(df["Id"].astype(int), df[text_col]))


def normalize_query(raw_text: str) -> str:
    """
    Applies the exact 01_prepro.py cleaning and Snowball stemming to a raw text query.
    """
    text = _HTML_RE.sub(" ", str(raw_text).lower())
    text = _NON_ALNUM_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    if _stemmer is not None and text:
        return " ".join(_stemmer.stem(w) for w in text.split())
    return text


def create_shingles(text: str, k: int) -> set[int]:
    """
    Creates word k-shingles from a given text and encodes them as 31-bit masked CRC32 integers.
    """
    words = text.split()
    if not words:
        return set()
    if len(words) < k:
        return {zlib.crc32(" ".join(words).encode("utf-8")) & 0x7FFFFFFF}
    return {
        # Mask top bit with 0x7FFFFFFF so x < 2^31 and (x * a + b) never overflows uint64
        zlib.crc32(" ".join(words[i : i + k]).encode("utf-8")) & 0x7FFFFFFF
        for i in range(len(words) - k + 1)
    }


def generate_hash_coeffs(num_hashes: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates random coefficients a in [1, 2^31 - 2] and b in [0, 2^31 - 2] for universal hashing.
    """
    rng = np.random.default_rng(seed)
    a = rng.integers(1, MERSENNE_PRIME, size=num_hashes, dtype=np.uint64)
    b = rng.integers(0, MERSENNE_PRIME, size=num_hashes, dtype=np.uint64)
    return a, b


def compute_minhash_signature(
    shingle_hashes: set[int],
    a: np.ndarray,
    b: np.ndarray,
    num_hashes: int = 128,
) -> np.ndarray:
    """
    Computes an overflow-safe uint32 MinHash signature for a set of 31-bit shingle hashes.
    """
    if not shingle_hashes:
        return np.full(num_hashes, MERSENNE_PRIME, dtype=np.uint32)

    # Convert shingle hashes to a NumPy column vector (num_shingles, 1)
    x = np.fromiter(shingle_hashes, dtype=np.uint64, count=len(shingle_hashes))[:, None]

    # h(x) = (x * a + b) mod prime
    hashes = (x * a[None, :] + b[None, :]) % MERSENNE_PRIME

    # Take minimum hash per permutation as uint32
    return hashes.min(axis=0).astype(np.uint32)


def build_lsh_index(
    text_data: dict[int, str],
    filtered_ids: set[int],
    a: np.ndarray,
    b: np.ndarray,
    k: int = 3,
    num_hashes: int = 128,
    bands: int = 16,
    rows: int = 8,
):
    """
    Computes MinHash signatures for filtered_ids and indexes them into LSH buckets.
    Each signature is split into b bands of r rows each (bands * rows == num_hashes).
    Two reviews sharing at least 1 identical band collide in the same bucket (s ~ (1/b)^(1/r)).
    """
    signatures: dict[int, np.ndarray] = {}
    buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(bands)]

    for doc_id in filtered_ids:
        doc_shingles = create_shingles(text_data.get(doc_id, ""), k=k)
        sig = compute_minhash_signature(doc_shingles, a, b, num_hashes=num_hashes)
        signatures[doc_id] = sig

        # Split signature into bands and hash each band into its bucket
        for band_idx in range(bands):
            start = band_idx * rows
            band_key = sig[start : start + rows].tobytes()
            buckets[band_idx][band_key].append(doc_id)

    return signatures, buckets


def pick_query_with_neighbors(
    filtered_ids: set[int],
    buckets: list[dict[bytes, list[int]]],
    seed: int | None = None,
) -> int:
    """
    Randomly selects a review ID from filtered_ids that shares at least one LSH bucket
    with another filtered review. Pass seed=None for a new review every run, or an
    integer seed (e.g. seed=7) for reproducible results.
    """
    rng = random.Random(seed)
    pool: set[int] = set()

    for band_dict in buckets:
        for bucket_docs in band_dict.values():
            valid = [d for d in bucket_docs if d in filtered_ids]
            if len(valid) >= 2:
                pool.update(valid)

    if pool:
        return rng.choice(sorted(pool))
    return rng.choice(sorted(filtered_ids))


def search_lsh(
    query_sig: np.ndarray,
    query_shingles: set[int],
    eligible_ids: set[int],
    text_data: dict[int, str],
    signatures: dict[int, np.ndarray],
    buckets: list[dict[bytes, list[int]]],
    bands: int = 16,
    rows: int = 8,
    k: int = 3,
    top_n: int = 5,
    exclude_id: int | None = None,
):
    """
    Probes LSH buckets for candidate IDs inside eligible_ids, ranks them by estimated
    MinHash Jaccard similarity, and verifies Top-N against exact shingle Jaccard.
    """
    # 1. Collect bucket collisions that also passed the C++ 4D spatial filter
    candidates: set[int] = set()
    for band_idx in range(bands):
        start = band_idx * rows
        band_key = query_sig[start : start + rows].tobytes()
        for doc_id in buckets[band_idx].get(band_key, ()):
            if doc_id in eligible_ids and doc_id != exclude_id:
                candidates.add(doc_id)

    # 2. Rank candidates by estimated MinHash Jaccard similarity
    scored = [
        (doc_id, float(np.mean(query_sig == signatures[doc_id])))
        for doc_id in candidates
    ]
    scored.sort(key=lambda x: x[1], reverse=True)
    top_hits = scored[:top_n]

    # 3. Compute exact shingle Jaccard similarity for Top-N correctness check
    results = []
    for doc_id, est_j in top_hits:
        doc_shingles = create_shingles(text_data.get(doc_id, ""), k=k)
        union_len = len(query_shingles | doc_shingles)
        exact_j = len(query_shingles & doc_shingles) / union_len if union_len > 0 else 0.0
        results.append((doc_id, est_j, exact_j, text_data.get(doc_id, "")))

    return results, len(candidates)


def export_hybrid_benchmarks(
    benchmark_rows: list[dict],
    tree_csv: str = "tree_benchmarks.csv",
    output_csv: str = "hybrid_benchmarks.csv",
):
    """
    Reads C++ Build_ms, Memory_MB, and Query_ms from tree_benchmarks.csv,
    combines them with Python LSH_Query_ms, and exports hybrid_benchmarks.csv.
    """
    tree_metrics: dict[str, dict[str, float]] = {}
    if os.path.exists(tree_csv):
        tree_df = pd.read_csv(tree_csv)
        for _, row in tree_df.iterrows():
            key = re.sub(r"[^a-z0-9]+", "_", str(row["Structure"]).lower()).strip("_")
            tree_metrics[key] = {
                "Build_ms": float(row["Build_ms"]),
                "Memory_MB": float(row["Memory_MB"]),
                "Query_ms": float(row["Query_ms"]),
            }

    for row in benchmark_rows:
        m = tree_metrics.get(row["Tree_Name"], {"Build_ms": 0.0, "Memory_MB": 0.0, "Query_ms": 0.0})
        row["Tree_Build_ms"] = round(m["Build_ms"], 4)
        row["Tree_Memory_MB"] = round(m["Memory_MB"], 4)
        row["Tree_Query_ms"] = round(m["Query_ms"], 4)
        row["Total_Hybrid_Query_ms"] = round(m["Query_ms"] + row["LSH_Query_ms"], 4)

    out_df = pd.DataFrame(benchmark_rows)
    out_df.to_csv(output_csv, index=False)
    print(f"\nSaved {output_csv} successfully.")


if __name__ == "__main__":
    K_SHINGLE = 3
    NUM_HASHES = 128
    BANDS = 16
    ROWS = 8
    TOP_N = 5

    '''Load CSV outputs'''
    time_start = time.time()
    filtered_sets = load_filtered_ids("filtered_*.csv")
    print(f"Sets loaded: {len(filtered_sets)}")
    for tree_name, ids in filtered_sets.items():
        print(f"Set '{tree_name}': {len(ids)} IDs | Sample: {list(ids)[:5]}")
    time_end = time.time()
    print(f"Time taken to load sets: {time_end - time_start:.2f} seconds")

    '''Load text dataset'''
    time_start = time.time()
    text_data = load_text_reviews("text_reviews.csv")
    print(f"Text data loaded: {len(text_data)} reviews")
    time_end = time.time()
    print(f"Time taken to load text data: {time_end - time_start:.2f} seconds")

    '''Coefficient Generating and LSH Index Build over 4D-Filtered IDs'''
    time_start = time.time()
    a, b = generate_hash_coeffs(NUM_HASHES, seed=42)
    filtered_ids = set().union(*filtered_sets.values())
    signatures, buckets = build_lsh_index(
        text_data, filtered_ids, a, b,
        k=K_SHINGLE, num_hashes=NUM_HASHES, bands=BANDS, rows=ROWS
    )
    time_end = time.time()
    print(f"Time taken to build LSH index ({len(signatures)} docs): {time_end - time_start:.2f} seconds")

    '''Get query
    Two modes: A. Query in raw text
               B. Existing review from filtered IDs with LSH neighbors
    '''
    query_v = "B"  # or "A"

    time_start = time.perf_counter()
    if query_v == "A":
        raw_query = "Amazing dark roast coffee beans, good flavor, cheap price."
        query = normalize_query(raw_query)
        exclude_id = None
    elif query_v == "B":
        first_tree_ids = filtered_sets[next(iter(filtered_sets))]
        chosen_id = pick_query_with_neighbors(first_tree_ids, buckets)
        query = text_data.get(chosen_id, "")
        exclude_id = chosen_id  # Prevent returning the query review itself
    time_end = time.perf_counter()
    print(f"Time taken to prepare query: {(time_end - time_start) * 1000.0:.4f} ms")
    print(f"Mode {query_v} (exclude_id={exclude_id}): {query[:120]}...")

    '''Shingling & MinHash Signature for Query'''
    time_start = time.perf_counter()
    shingles = create_shingles(query, k=K_SHINGLE)
    minhash_signature = compute_minhash_signature(shingles, a, b, num_hashes=NUM_HASHES)
    time_end = time.perf_counter()
    print(f"Time taken for query shingling & hashing: {(time_end - time_start) * 1000.0:.4f} ms")

    '''Search LSH & print closest review(s) per 4D spatial structure'''
    benchmark_rows = []
    for tree_name, eligible_ids in filtered_sets.items():
        q_start = time.perf_counter()
        top_results, num_candidates = search_lsh(
            query_sig=minhash_signature,
            query_shingles=shingles,
            eligible_ids=eligible_ids,
            text_data=text_data,
            signatures=signatures,
            buckets=buckets,
            bands=BANDS,
            rows=ROWS,
            k=K_SHINGLE,
            top_n=TOP_N,
            exclude_id=exclude_id,
        )
        lsh_ms = (time.perf_counter() - q_start) * 1000.0

        print(f"\n=== {tree_name} + LSH ===")
        print(f"Filtered IDs: {len(eligible_ids)} | LSH Candidates: {num_candidates} | LSH Query Time: {lsh_ms:.3f} ms")

        if not top_results:
            print("No similar review crossed the LSH threshold.")
        else:
            best_id, best_est, best_exact, best_text = top_results[0]
            print(f"Closest Review -> Id={best_id} | Est Jaccard={best_est:.4f} | Exact Jaccard={best_exact:.4f}")
            print(f"Closest Text   -> {best_text}")

            if len(top_results) > 1:
                print("Other Top-5 Matches:")
                for rank, (doc_id, est_j, exact_j, doc_text) in enumerate(top_results[1:], start=2):
                    print(f"  #{rank} Id={doc_id} | Est={est_j:.4f} | Exact={exact_j:.4f} | {doc_text[:70]}...")

        benchmark_rows.append({
            "Tree_Name": tree_name,
            "Filtered_Count": len(eligible_ids),
            "LSH_Candidates": num_candidates,
            "LSH_Query_ms": round(lsh_ms, 4),
            "Top1_Est_Jaccard": round(top_results[0][1], 4) if top_results else 0.0,
            "Top1_Exact_Jaccard": round(top_results[0][2], 4) if top_results else 0.0,
        })

    '''Export combined C++ + Python hybrid benchmarks to CSV'''
    export_hybrid_benchmarks(benchmark_rows, tree_csv="tree_benchmarks.csv", output_csv="hybrid_benchmarks.csv")