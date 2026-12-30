"""Experiment driver for the `tokenizer_experiments` deliverables (handout section 2.7).

Subcommands (each writes a JSON file into --out-dir; `report` turns them into report.md):

  analyze   (a) compression ratio (bytes/token) of 10 sampled documents from TinyStories and
                OpenWebText, under both tokenizers (4 combinations), plus a larger sample
                for a more stable estimate.
            (b) what happens to OpenWebText under the TinyStories tokenizer: ratio change,
                byte-level fallback, the words that fragment most, a side-by-side example.
            (c) single-process throughput (bytes/s) of encode() and encode_iterable() with a
                cold cache, and the time this implies for the Pile (825 GB).
            -> analyze.json

  encode    (d) encode a whole text file into a uint16 NumPy array (.npy), in parallel.
                The file is cut at `<|endoftext|>` boundaries, so encoding the chunks
                separately gives exactly the IDs of encoding the whole file. Spot-checks
                random chunks afterwards (re-encode + roundtrip).
            -> encode_<name>.json (also copied next to the .npy)

  report    collect the JSON files in --out-dir into report.md, with drafted answers.

Usually launched through experiments/run_tokenizer_experiments.sh.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import resource
import sys
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from cs336_basics.pretokenization_example import find_chunk_boundaries  # noqa: E402
from tokenizer.tokenizer import PAT, Tokenizer  # noqa: E402

EOT = "<|endoftext|>"
SPECIAL_TOKENS = [EOT]
PILE_BYTES = 825e9  # "825GB" in the handout, taken as decimal GB
UINT16_LIMIT = 2**16


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def fmt_bytes(n: float) -> str:
    for unit in ["B", "KiB", "MiB", "GiB", "TiB"]:
        if abs(n) < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} PiB"


def fmt_dur(s: float) -> str:
    if s < 120:
        return f"{s:.1f} s"
    if s < 2 * 3600:
        return f"{s / 60:.1f} min"
    if s < 3 * 86400:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} days"


def load_tokenizer(tok_dir: Path) -> Tokenizer:
    return Tokenizer.from_files(tok_dir / "vocab.pkl", tok_dir / "merges.pkl", SPECIAL_TOKENS)


def show(b: bytes) -> str:
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return repr(b)[2:-1]


def pieces(tok: Tokenizer, text: str) -> list[bytes]:
    return [tok.vocab[i] for i in tok.encode(text)]


def write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def host_info() -> dict:
    return {
        "hostname": platform.node(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }


def read_documents(path: Path, max_bytes: int | None = None) -> list[str]:
    """Documents of a `<|endoftext|>`-separated file, stripped, empty ones dropped."""
    with open(path, "rb") as f:
        data = f.read(max_bytes) if max_bytes else f.read()
    if max_bytes and len(data) == max_bytes:  # drop the (probably partial) last document
        cut = data.rfind(EOT.encode())
        data = data[:cut] if cut > 0 else data
    text = data.decode("utf-8", errors="ignore")
    return [d.strip() for d in text.split(EOT) if d.strip()]


def read_prefix(path: Path, max_bytes: int) -> str:
    """First ~max_bytes of a file, cut before the last `<|endoftext|>` so no document is split."""
    with open(path, "rb") as f:
        data = f.read(max_bytes)
    cut = data.rfind(EOT.encode())
    if 0 < cut and len(data) == max_bytes:
        data = data[:cut]
    return data.decode("utf-8")


# --------------------------------------------------------------------------- #
# (a) + (b): compression
# --------------------------------------------------------------------------- #
def compression(tok: Tokenizer, docs: list[str]) -> dict:
    n_bytes = n_tokens = 0
    per_doc = []
    for d in docs:
        b = len(d.encode("utf-8"))
        t = len(tok.encode(d))
        n_bytes += b
        n_tokens += t
        per_doc.append({"bytes": b, "tokens": t, "ratio": b / t if t else None})
    ratios = [p["ratio"] for p in per_doc if p["ratio"]]
    return {
        "docs": len(docs),
        "bytes": n_bytes,
        "tokens": n_tokens,
        "ratio": n_bytes / n_tokens if n_tokens else None,  # aggregate: total bytes / total tokens
        "mean_doc_ratio": sum(ratios) / len(ratios) if ratios else None,
        "min_doc_ratio": min(ratios, default=None),
        "max_doc_ratio": max(ratios, default=None),
        "per_doc": per_doc,
    }


def token_stats(tok: Tokenizer, docs: list[str]) -> dict:
    """What kind of tokens a tokenizer emits on some text (byte fallback, lengths, ...)."""
    ids = [i for d in docs for i in tok.encode(d)]
    lens = [len(tok.vocab[i]) for i in ids]
    single = [tok.vocab[i] for i in ids if len(tok.vocab[i]) == 1]
    return {
        "tokens": len(ids),
        "distinct_ids_used": len(set(ids)),
        "vocab_fraction_used": len(set(ids)) / len(tok.vocab),
        "mean_token_bytes": sum(lens) / len(lens) if lens else None,
        "single_byte_token_frac": len(single) / len(ids) if ids else None,
        "non_ascii_single_byte_frac": sum(b[0] >= 128 for b in single) / len(ids) if ids else None,
    }


def fragmentation(tok_a: Tokenizer, tok_b: Tokenizer, docs: list[str], top: int) -> dict:
    """Per pretoken: tokens under A vs B. Lists the word-like pretokens A splits up most."""
    counts = Counter(m.group() for d in docs for m in PAT.finditer(d))
    total = sum(counts.values())
    a_tok = b_tok = 0
    a_single = b_single = 0
    rows = []
    for pt, c in counts.items():
        la, lb = len(tok_a.bpe(pt)), len(tok_b.bpe(pt))
        a_tok += c * la
        b_tok += c * lb
        a_single += c * (la == 1)
        b_single += c * (lb == 1)
        if any(ch.isalpha() for ch in pt) and la > lb:
            rows.append((la - lb, c, pt, la, lb))
    rows.sort(key=lambda r: (-r[0] * r[1], -r[0]))  # most extra tokens in total first

    def split(tok: Tokenizer, pt: str) -> list[str]:
        return [show(tok.vocab[i]) for i in tok.bpe(pt)]

    worst_freq = [
        {"pretoken": pt, "count": c, "tokens_a": la, "tokens_b": lb, "pieces_a": split(tok_a, pt), "pieces_b": split(tok_b, pt)}
        for _, c, pt, la, lb in rows[:top]
    ]
    by_len = sorted(rows, key=lambda r: (-r[3], -r[1]))[:top]  # most pieces under A
    worst_len = [
        {"pretoken": pt, "count": c, "tokens_a": la, "tokens_b": lb, "pieces_a": split(tok_a, pt), "pieces_b": split(tok_b, pt)}
        for _, c, pt, la, lb in by_len
    ]
    return {
        "pretokens": total,
        "distinct_pretokens": len(counts),
        "tokens_per_pretoken_a": a_tok / total if total else None,
        "tokens_per_pretoken_b": b_tok / total if total else None,
        "pretokens_one_token_a": a_single / total if total else None,
        "pretokens_one_token_b": b_single / total if total else None,
        "most_extra_tokens": worst_freq,
        "most_pieces": worst_len,
    }


def side_by_side(toks: dict[str, Tokenizer], text: str, max_chars: int) -> dict:
    snippet = text[:max_chars]
    if len(text) > max_chars and " " in snippet:
        snippet = snippet[: snippet.rfind(" ")]
    return {"text": snippet, **{name: [show(b) for b in pieces(t, snippet)] for name, t in toks.items()}}


# --------------------------------------------------------------------------- #
# (c): throughput
# --------------------------------------------------------------------------- #
def throughput(tok_dir: Path, text: str) -> dict:
    n_bytes = len(text.encode("utf-8"))

    t0 = time.perf_counter()
    tok = load_tokenizer(tok_dir)
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    ids = tok.encode(text)
    enc_s = time.perf_counter() - t0
    cache = tok.bpe.cache_info()

    tok2 = load_tokenizer(tok_dir)  # fresh instance -> cold cache, same starting point
    lines = text.splitlines(keepends=True)
    t0 = time.perf_counter()
    ids2 = list(tok2.encode_iterable(lines))
    it_s = time.perf_counter() - t0

    return {
        "bytes": n_bytes,
        "tokens": len(ids),
        "load_s": load_s,
        "encode_s": enc_s,
        "encode_bytes_per_s": n_bytes / enc_s,
        "encode_iterable_s": it_s,
        "encode_iterable_bytes_per_s": n_bytes / it_s,
        "encode_iterable_matches_encode": ids == ids2,
        "roundtrip_ok": tok.decode(ids) == text,
        "cache": {"hits": cache.hits, "misses": cache.misses, "maxsize": cache.maxsize, "currsize": cache.currsize,
                  "hit_rate": cache.hits / max(cache.hits + cache.misses, 1)},
        "pile_seconds_1proc": PILE_BYTES / (n_bytes / enc_s),
    }


def cmd_analyze(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    tok_dirs = {"TinyStories": args.ts_tok, "OpenWebText": args.owt_tok}
    toks = {name: load_tokenizer(d) for name, d in tok_dirs.items()}
    data = {"TinyStories": args.ts_data, "OpenWebText": args.owt_data}

    out: dict = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "host": host_info(),
        "config": {
            "seed": args.seed, "num_docs": args.num_docs, "extra_docs": args.extra_docs,
            "throughput_mb": args.throughput_mb,
            "tokenizers": {k: str(v) for k, v in tok_dirs.items()},
            "data": {k: str(v) for k, v in data.items()},
        },
        "tokenizers": {name: {"vocab_size": len(t.vocab), "merges": len(t.ranks)} for name, t in toks.items()},
    }

    # ---- (a) + (b) compression on sampled documents
    samples, big_samples = {}, {}
    for name, path in data.items():
        print(f"[analyze] reading documents from {path}", flush=True)
        docs = read_documents(path, int(args.doc_pool_mb * 2**20) if args.doc_pool_mb else None)
        samples[name] = rng.sample(docs, min(args.num_docs, len(docs)))
        big_samples[name] = rng.sample(docs, min(args.extra_docs, len(docs))) if args.extra_docs else []
        out.setdefault("doc_pool", {})[name] = len(docs)
        del docs

    comp = {}
    for dname in data:
        for tname, tok in toks.items():
            key = f"{tname} tokenizer / {dname} docs"
            print(f"[analyze] compression: {key}", flush=True)
            entry = {"tokenizer": tname, "data": dname, "sample": compression(tok, samples[dname])}
            if big_samples[dname]:
                c = compression(tok, big_samples[dname])
                c.pop("per_doc")
                entry["big_sample"] = c
            comp[key] = entry
    out["compression"] = comp
    out["sample_docs"] = {
        name: [{"bytes": len(d.encode()), "preview": d[:80].replace("\n", " ")} for d in docs]
        for name, docs in samples.items()
    }

    # ---- (b) OWT text under the TinyStories tokenizer
    owt_docs = big_samples["OpenWebText"] or samples["OpenWebText"]
    print("[analyze] (b) OWT docs under the TinyStories tokenizer", flush=True)
    out["cross"] = {
        "token_stats": {name: token_stats(t, owt_docs) for name, t in toks.items()},
        "fragmentation": fragmentation(toks["TinyStories"], toks["OpenWebText"], owt_docs, args.top),
        "example": side_by_side(toks, samples["OpenWebText"][0], args.example_chars),
    }

    # ---- (c) throughput, each tokenizer on its own data, single process, cold cache
    thr = {}
    for name in data:
        text = read_prefix(data[name], int(args.throughput_mb * 2**20))
        print(f"[analyze] (c) throughput: {name} tokenizer on {fmt_bytes(len(text.encode()))} of {name}", flush=True)
        thr[name] = throughput(tok_dirs[name], text)
        print(f"          {thr[name]['encode_bytes_per_s'] / 2**20:.2f} MiB/s encode, "
              f"{thr[name]['encode_iterable_bytes_per_s'] / 2**20:.2f} MiB/s encode_iterable", flush=True)
    out["throughput"] = thr

    write_json(out, args.out_dir / "analyze.json")
    print(f"[analyze] wrote {args.out_dir / 'analyze.json'}")


# --------------------------------------------------------------------------- #
# (d): encode a whole file to uint16
# --------------------------------------------------------------------------- #
_TOK: Tokenizer | None = None


def _init_worker(tok_dir: str) -> None:
    global _TOK
    _TOK = load_tokenizer(Path(tok_dir))


def _encode_chunk(task: tuple[str, int, int]) -> np.ndarray:
    path, start, end = task
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8")
    ids = _TOK.encode(text)  # type: ignore[union-attr]
    arr = np.array(ids, dtype=np.int64)
    if arr.size and (arr.min() < 0 or arr.max() >= UINT16_LIMIT):
        raise ValueError(f"token id out of uint16 range in bytes {start}..{end}")
    return arr.astype(np.uint16)


def npy_header(n: int) -> bytes:
    import io

    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(buf, {"descr": "<u2", "fortran_order": False, "shape": (n,)})
    return buf.getvalue()


def cmd_encode(args: argparse.Namespace) -> None:
    tok = load_tokenizer(args.tok)
    vocab_size = len(tok.vocab)
    if max(tok.vocab) >= UINT16_LIMIT:
        sys.exit(f"vocab has ids up to {max(tok.vocab)}; does not fit in uint16")

    path = args.input
    size = path.stat().st_size
    chunk_bytes = int(args.chunk_mb * 2**20)
    n_chunks = max(math.ceil(size / chunk_bytes), min(4 * args.num_processes, math.ceil(size / 2**20)), 1)
    with open(path, "rb") as f:
        bounds = find_chunk_boundaries(f, n_chunks, EOT.encode())
    tasks = [(str(path), s, e) for s, e in zip(bounds[:-1], bounds[1:])]
    print(f"[encode] {args.name}: {path} ({fmt_bytes(size)}) -> {args.output}, "
          f"{len(tasks)} chunks, {args.num_processes} workers", flush=True)

    # .npy written in place: placeholder header first, real one at the end. The header is padded
    # to a multiple of 64 bytes, so a 1-digit and a 15-digit shape give the same header length.
    header_len = len(npy_header(10**15))
    assert len(npy_header(0)) == header_len
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name + ".partial")
    offsets = []  # token offset of each chunk, for the spot-check
    n_tokens = 0
    t0 = time.perf_counter()
    with open(partial, "wb") as out:
        out.write(npy_header(10**15))
        if args.num_processes <= 1:
            _init_worker(str(args.tok))
            results = (_encode_chunk(t) for t in tasks)
            for arr in tqdm(results, total=len(tasks), desc=f"encode {args.name}", unit="chunk"):
                offsets.append(n_tokens)
                n_tokens += arr.size
                out.write(arr.tobytes())
        else:
            with ProcessPoolExecutor(args.num_processes, initializer=_init_worker, initargs=(str(args.tok),)) as ex, \
                    tqdm(total=len(tasks), desc=f"encode {args.name}", unit="chunk") as bar:
                pending: deque = deque()
                it = iter(tasks)
                window = 2 * args.num_processes  # bounds finished results held in memory
                for t in it:
                    pending.append(ex.submit(_encode_chunk, t))
                    if len(pending) >= window:
                        break
                while pending:
                    arr = pending.popleft().result()  # in file order
                    offsets.append(n_tokens)
                    n_tokens += arr.size
                    out.write(arr.tobytes())
                    bar.update(1)
                    nxt = next(it, None)
                    if nxt is not None:
                        pending.append(ex.submit(_encode_chunk, nxt))
        wall = time.perf_counter() - t0
        out.seek(0)
        out.write(npy_header(n_tokens))
    assert partial.stat().st_size == header_len + 2 * n_tokens
    os.replace(partial, args.output)
    print(f"[encode] {n_tokens:,} tokens in {fmt_dur(wall)} ({size / wall / 2**20:.2f} MiB/s)", flush=True)

    # ---- checks
    arr = np.load(args.output, mmap_mode="r")
    checks = {"shape_matches": arr.shape == (n_tokens,), "dtype_uint16": arr.dtype == np.uint16}
    eot_id = tok.vocab_inv[EOT.encode()]
    max_id = n_eot = 0
    block = 64 * 2**20  # scan in blocks: a full-size boolean mask would be as large as the file
    for i in range(0, n_tokens, block):
        part = np.asarray(arr[i: i + block])
        max_id = max(max_id, int(part.max()))
        n_eot += int(np.count_nonzero(part == eot_id))
    checks["max_id_below_vocab_size"] = max_id < vocab_size
    rng = random.Random(args.seed)
    spot = []
    for k in sorted(rng.sample(range(len(tasks)), min(args.verify_chunks, len(tasks)))):
        _, s, e = tasks[k]
        with open(path, "rb") as f:
            f.seek(s)
            text = f.read(e - s).decode("utf-8")
        fresh = load_tokenizer(args.tok)
        ids = fresh.encode(text)
        stored = arr[offsets[k]: offsets[k] + len(ids)]
        spot.append({"chunk": k, "bytes": e - s, "tokens": len(ids),
                     "ids_match": bool(np.array_equal(stored, np.array(ids, dtype=np.uint16))),
                     "roundtrip_ok": fresh.decode(ids) == text})
    checks["spot_checks_ok"] = all(c["ids_match"] and c["roundtrip_ok"] for c in spot)

    usage_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    usage_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    result = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "host": host_info(),
        "name": args.name,
        "input": str(path),
        "tokenizer": str(args.tok),
        "vocab_size": vocab_size,
        "output": str(args.output),
        "input_bytes": size,
        "tokens": n_tokens,
        "documents_eot": n_eot,
        "bytes_per_token": size / n_tokens if n_tokens else None,
        "output_bytes": args.output.stat().st_size,
        "int32_bytes_would_be": 4 * n_tokens,
        "int64_bytes_would_be": 8 * n_tokens,
        "num_processes": args.num_processes,
        "chunks": len(tasks),
        "wall_s": wall,
        "bytes_per_s": size / wall,
        "pile_seconds_at_this_rate": PILE_BYTES / (size / wall),
        "peak_rss_main_bytes": usage_self,
        "peak_rss_largest_worker_bytes": usage_child,
        "spot_checks": spot,
        "checks": checks,
    }
    write_json(result, args.out_dir / f"encode_{args.name}.json")
    write_json(result, args.output.with_suffix(".json"))
    bad = [k for k, ok in checks.items() if not ok]
    print(f"[encode] checks: {'all ok' if not bad else 'FAILED ' + ', '.join(bad)}")
    if bad:
        sys.exit(2)


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def md_escape(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", "\\n").replace("`", "'")


def cmd_report(args: argparse.Namespace) -> None:
    d = args.out_dir
    an = json.loads((d / "analyze.json").read_text()) if (d / "analyze.json").exists() else None
    encs = {p.stem.removeprefix("encode_"): json.loads(p.read_text()) for p in sorted(d.glob("encode_*.json"))}
    L: list[str] = ["# Tokenizer experiments (section 2.7)", ""]

    if an:
        cfg = an["config"]
        L += [
            f"- Date: {an['timestamp']}, host `{an['host']['hostname']}` ({an['host']['cpu_count']} CPUs), "
            f"Python {an['host']['python']}",
            "- Tokenizers: " +", ".join(f"{k} `{v}` (vocab {an['tokenizers'][k]['vocab_size']:,})"
                                          for k, v in cfg["tokenizers"].items()),
            f"- Documents sampled (seed {cfg['seed']}) from: " + ", ".join(f"{k} `{v}`" for k, v in cfg["data"].items()),
            "",
        ]
        comp = an["compression"]
        ts_ts = comp["TinyStories tokenizer / TinyStories docs"]["sample"]["ratio"]
        owt_owt = comp["OpenWebText tokenizer / OpenWebText docs"]["sample"]["ratio"]
        ts_owt = comp["TinyStories tokenizer / OpenWebText docs"]["sample"]["ratio"]
        owt_ts = comp["OpenWebText tokenizer / TinyStories docs"]["sample"]["ratio"]

        # ---- (a)
        L += ["## (a) Compression ratio on 10 sampled documents", "",
              "Compression ratio = total UTF-8 bytes / total tokens over the sampled documents "
              "(the `<|endoftext|>` separators are not included).", "",
              "| tokenizer | documents | docs | bytes | tokens | bytes/token | per-doc range | "
              f"bytes/token on {cfg['extra_docs']} docs |",
              "|---|---|---|---|---|---|---|---|"]
        for e in comp.values():
            s = e["sample"]
            big = e.get("big_sample")
            big_str = f"{big['ratio']:.2f}" if big else "–"
            L.append(f"| {e['tokenizer']} | {e['data']} | {s['docs']} | {s['bytes']:,} | {s['tokens']:,} | "
                     f"**{s['ratio']:.2f}** | {s['min_doc_ratio']:.2f}–{s['max_doc_ratio']:.2f} | {big_str} |")
        L += ["", "Sampled documents:", ""]
        for name, docs in an["sample_docs"].items():
            L += [f"- {name}: " + ", ".join(f"{x['bytes']:,} B" for x in docs)]
        L.append("")

        # ---- (b)
        cross = an["cross"]
        ts_st, owt_st = cross["token_stats"]["TinyStories"], cross["token_stats"]["OpenWebText"]
        fr = cross["fragmentation"]
        L += ["## (b) OpenWebText under the TinyStories tokenizer", "",
              f"Statistics over the OpenWebText sample ({cfg['extra_docs'] or cfg['num_docs']} documents):", "",
              "| | TinyStories tokenizer | OpenWebText tokenizer |", "|---|---|---|",
              f"| bytes/token (10 docs) | {ts_owt:.2f} | {owt_owt:.2f} |",
              f"| tokens | {ts_st['tokens']:,} | {owt_st['tokens']:,} |",
              f"| mean bytes per emitted token | {ts_st['mean_token_bytes']:.2f} | {owt_st['mean_token_bytes']:.2f} |",
              f"| tokens per pretoken | {fr['tokens_per_pretoken_a']:.2f} | {fr['tokens_per_pretoken_b']:.2f} |",
              f"| pretokens that are a single token | {100 * fr['pretokens_one_token_a']:.1f}% | {100 * fr['pretokens_one_token_b']:.1f}% |",
              f"| tokens that are a single byte | {100 * ts_st['single_byte_token_frac']:.1f}% | {100 * owt_st['single_byte_token_frac']:.1f}% |",
              f"| ...of which non-ASCII bytes | {100 * ts_st['non_ascii_single_byte_frac']:.1f}% | {100 * owt_st['non_ascii_single_byte_frac']:.1f}% |",
              f"| distinct token IDs used | {ts_st['distinct_ids_used']:,} ({100 * ts_st['vocab_fraction_used']:.0f}% of vocab) | "
              f"{owt_st['distinct_ids_used']:,} ({100 * owt_st['vocab_fraction_used']:.0f}% of vocab) |",
              "",
              "Words that cost the most extra tokens under the TinyStories tokenizer (count × extra tokens):", "",
              "| pretoken | count | TinyStories pieces | OpenWebText pieces |", "|---|---|---|---|"]
        for r in fr["most_extra_tokens"]:
            L.append(f"| `{md_escape(r['pretoken'])}` | {r['count']} | `{md_escape(' | '.join(r['pieces_a']))}` | "
                     f"`{md_escape(' | '.join(r['pieces_b']))}` |")
        L += ["", "Pretokens split into the most pieces by the TinyStories tokenizer:", "",
              "| pretoken | TinyStories tokens | OpenWebText tokens |", "|---|---|---|"]
        for r in fr["most_pieces"]:
            L.append(f"| `{md_escape(r['pretoken'][:60])}` | {r['tokens_a']} | {r['tokens_b']} |")
        ex = cross["example"]
        L += ["", "Example (start of the first sampled OWT document; `|` marks token boundaries):", "", "```",
              ex["text"], "", "TinyStories tokenizer (" + str(len(ex["TinyStories"])) + " tokens):",
              "|".join(ex["TinyStories"]), "", "OpenWebText tokenizer (" + str(len(ex["OpenWebText"])) + " tokens):",
              "|".join(ex["OpenWebText"]), "```", ""]

        # ---- (c)
        thr = an["throughput"]
        L += ["## (c) Throughput", "",
              "Single process, fresh tokenizer (cold BPE cache), each tokenizer on the start of its own "
              "validation file. `encode_iterable` is fed the same text line by line.", "",
              "| tokenizer | text | encode | encode_iterable | same IDs | roundtrip | BPE cache hit rate | Pile (825 GB) at this rate |",
              "|---|---|---|---|---|---|---|---|"]
        for name, t in thr.items():
            L.append(f"| {name} | {fmt_bytes(t['bytes'])} | {t['encode_bytes_per_s'] / 2**20:.2f} MiB/s | "
                     f"{t['encode_iterable_bytes_per_s'] / 2**20:.2f} MiB/s | {t['encode_iterable_matches_encode']} | "
                     f"{t['roundtrip_ok']} | {100 * t['cache']['hit_rate']:.1f}% | {fmt_dur(t['pile_seconds_1proc'])} |")
        L.append("")
    else:
        L += ["_analyze.json not found: (a)–(c) were not run._", ""]

    # ---- (d)
    L += ["## (d) Encoded datasets", ""]
    if encs:
        L += ["| dataset | input | tokens | bytes/token | `<\\|endoftext\\|>` | .npy size | workers | wall | throughput | Pile at this rate | checks |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, e in encs.items():
            ok = all(e["checks"].values())
            L.append(f"| {name} | {fmt_bytes(e['input_bytes'])} | {e['tokens']:,} | {e['bytes_per_token']:.2f} | "
                     f"{e['documents_eot']:,} | {fmt_bytes(e['output_bytes'])} | {e['num_processes']} | {fmt_dur(e['wall_s'])} | "
                     f"{e['bytes_per_s'] / 2**20:.2f} MiB/s | {fmt_dur(e['pile_seconds_at_this_rate'])} | "
                     f"{'ok' if ok else 'FAILED'} |")
        L += ["", "Output files: " + ", ".join(f"`{e['output']}`" for e in encs.values()), ""]
    else:
        L += ["_No encode_*.json found: (d) was not run._", ""]

    # ---- drafted answers
    L += ["## Drafted answers (check before submitting)", ""]
    if an:
        thr = an["throughput"]
        owt_rate = thr["OpenWebText"]["encode_bytes_per_s"]
        ts_rate = thr["TinyStories"]["encode_bytes_per_s"]
        par = encs.get("owt_train") or (next(iter(encs.values())) if encs else None)
        L += [
            f"**(a)** On 10 sampled documents, the TinyStories tokenizer (10K) compresses TinyStories to "
            f"{ts_ts:.2f} bytes/token and the OpenWebText tokenizer (32K) compresses OpenWebText to {owt_owt:.2f} "
            "bytes/token.",
            "",
            f"**(b)** With the TinyStories tokenizer, the OpenWebText sample compresses to only {ts_owt:.2f} bytes/token "
            f"instead of {owt_owt:.2f} ({100 * (owt_owt / ts_owt - 1):.0f}% more tokens): words that are rare in "
            "children's stories (names, technical terms, numbers, non-English text) are split into short pieces "
            "or single bytes. (In the other direction the OWT tokenizer gets "
            f"{owt_ts:.2f} bytes/token on TinyStories vs {ts_ts:.2f} for the TinyStories tokenizer.)",
            "",
            f"**(c)** Single-process throughput is about {ts_rate / 1e6:.1f} MB/s on TinyStories and "
            f"{owt_rate / 1e6:.1f} MB/s on OpenWebText, so tokenizing the Pile (825 GB, closer to OWT-like text) "
            f"would take about {fmt_dur(PILE_BYTES / owt_rate)} on one core"
            + (f", or about {fmt_dur(par['pile_seconds_at_this_rate'])} at the {par['bytes_per_s'] / 1e6:.1f} MB/s "
               f"measured with {par['num_processes']} processes in (d)." if par else "."),
            "",
        ]
    vs = sorted({e["vocab_size"] for e in encs.values()}) or ([an["tokenizers"][k]["vocab_size"] for k in an["tokenizers"]] if an else [])
    L += [
        "**(d)** Both vocabularies (" + ", ".join(f"{v:,}" for v in vs) + " IDs) are smaller than 2^16 = 65,536, so every "
        "token ID fits in an unsigned 16-bit integer; uint16 uses half the space of int32 (a quarter of int64) "
        "and is the smallest NumPy integer type that fits, which matters because the token arrays are "
        "memory-mapped and read many times during training.",
        "",
    ]
    (d / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"[report] wrote {d / 'report.md'}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="(a) compression, (b) cross-domain, (c) throughput")
    a.add_argument("--ts-tok", type=Path, required=True, help="dir with vocab.pkl, merges.pkl")
    a.add_argument("--owt-tok", type=Path, required=True)
    a.add_argument("--ts-data", type=Path, required=True, help="text file to sample TinyStories docs from")
    a.add_argument("--owt-data", type=Path, required=True)
    a.add_argument("--num-docs", type=int, default=10)
    a.add_argument("--extra-docs", type=int, default=1000, help="larger sample for a stabler estimate (0 = off)")
    a.add_argument("--doc-pool-mb", type=float, default=0, help="only sample from the first N MiB (0 = whole file)")
    a.add_argument("--throughput-mb", type=float, default=20)
    a.add_argument("--example-chars", type=int, default=400)
    a.add_argument("--top", type=int, default=15)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out-dir", type=Path, required=True)

    e = sub.add_parser("encode", help="(d) encode a file to a uint16 .npy")
    e.add_argument("--tok", type=Path, required=True)
    e.add_argument("--input", type=Path, required=True)
    e.add_argument("--output", type=Path, required=True, help=".npy path")
    e.add_argument("--name", required=True, help="label, e.g. ts_train")
    e.add_argument("--num-processes", type=int, default=os.cpu_count() or 1)
    e.add_argument("--chunk-mb", type=float, default=16)
    e.add_argument("--verify-chunks", type=int, default=2)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out-dir", type=Path, required=True)

    r = sub.add_parser("report", help="collect JSON files into report.md")
    r.add_argument("--out-dir", type=Path, required=True)

    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    {"analyze": cmd_analyze, "encode": cmd_encode, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
