"""Exact-loop detection and repetition statistics for greedy continuations."""
import zlib

import numpy as np

MIN_LOOP_TOKENS = 24
COPIES = 3
BASE = np.uint64(1000003)


def failure(reversed_ids):
    """KMP failure function of the reversed continuation: borders of every suffix."""
    n = len(reversed_ids)
    pi = [0] * n
    k = 0
    for i in range(1, n):
        while k and reversed_ids[i] != reversed_ids[k]:
            k = pi[k - 1]
        if reversed_ids[i] == reversed_ids[k]:
            k += 1
        pi[i] = k
    return pi


def longest_loop(ids, min_tokens=MIN_LOOP_TOKENS, copies=COPIES):
    """(length, period) of the longest suffix that repeats one period `copies` times over
    at least `min_tokens` tokens; (0, 0) when the continuation does not end in a loop."""
    pi = failure(ids[::-1])
    for k in range(len(ids), min_tokens - 1, -1):
        period = k - pi[k - 1]
        if copies * period <= k:
            return k, period
    return 0, 0


def repetition_stats(ids):
    """Distinct-n shares, the repeated 4-gram share and the first repeated 4-gram position."""
    g = np.asarray(ids, dtype=np.uint64)
    out = {}
    for n in (1, 2, 4):
        if len(g) < n:
            out[f"distinct{n}"] = 1.0
            continue
        h = g
        for width in range(2, n + 1):
            h = h[:-1] * BASE + g[width - 1 :]
        s = np.sort(h, kind="stable")
        dup = int((s[1:] == s[:-1]).sum())
        out[f"distinct{n}"] = (len(s) - dup) / len(s)
        if n == 4:
            out["rep4"] = dup / len(s)
            out["first_repeat"] = -1
            if dup:
                order = np.argsort(h, kind="stable")
                sv = h[order]
                out["first_repeat"] = int(order[1:][sv[1:] == sv[:-1]].min())
    return out


def zlib_ratio(ids):
    raw = np.asarray(ids, dtype=np.uint32).tobytes()
    return len(zlib.compress(raw, 6)) / max(1, len(raw))


def record_metrics(ids, min_tokens=MIN_LOOP_TOKENS, copies=COPIES):
    """Loop and repetition metrics of one continuation."""
    length = len(ids)
    loop_len, period = longest_loop(ids, min_tokens, copies) if length >= min_tokens else (0, 0)
    stats = repetition_stats(ids) if length >= 5 else dict(distinct1=1.0, distinct2=1.0, distinct4=1.0, rep4=0.0, first_repeat=-1)
    return dict(
        length=length,
        loop_length=loop_len,
        loop_period=period,
        loop_share=loop_len / max(1, length),
        tokens_before_loop=length - loop_len,
        zlib_ratio=zlib_ratio(ids) if length else 1.0,
        **stats,
    )


def percentiles(values):
    if not len(values):
        return dict(count=0)
    array = np.asarray(values, dtype=np.float64)
    return dict(
        count=int(len(array)),
        min=float(array.min()),
        p25=float(np.percentile(array, 25)),
        median=float(np.percentile(array, 50)),
        p75=float(np.percentile(array, 75)),
        p90=float(np.percentile(array, 90)),
        max=float(array.max()),
    )


def summarize(metrics):
    """Aggregate loop statistics over the per-record metrics of one model and prompt set."""
    if not metrics:
        return dict(records=0)
    length = np.array([m["length"] for m in metrics], dtype=float)
    loop = np.array([m["loop_length"] for m in metrics], dtype=float)
    period = np.array([m["loop_period"] for m in metrics], dtype=float)
    has = loop > 0
    total = float(length.sum())
    buckets = {}
    for p in period[has]:
        p = int(p)
        key = "1" if p == 1 else "2-5" if p <= 5 else "6-20" if p <= 20 else "21-50" if p <= 50 else "51-200" if p <= 200 else ">200"
        buckets[key] = buckets.get(key, 0) + 1
    return dict(
        records=len(metrics),
        total_tokens=total,
        length=percentiles(length.tolist()),
        loop_rate=float(has.mean()),
        loop_token_share=float(loop.sum() / total) if total else 0.0,
        loop_share_median_among_loops=float(np.median((loop / np.maximum(length, 1))[has])) if has.any() else None,
        tokens_before_loop_median=float(np.median((length - loop)[has])) if has.any() else None,
        period_median=float(np.median(period[has])) if has.any() else None,
        period_buckets=buckets,
        distinct1=float(sum(m["distinct1"] * m["length"] for m in metrics) / total) if total else None,
        distinct2=float(sum(m["distinct2"] * m["length"] for m in metrics) / total) if total else None,
        distinct4=float(sum(m["distinct4"] * m["length"] for m in metrics) / total) if total else None,
        rep4=float(sum(m["rep4"] * m["length"] for m in metrics) / total) if total else None,
        zlib_ratio=float(np.mean([m["zlib_ratio"] for m in metrics])),
    )
