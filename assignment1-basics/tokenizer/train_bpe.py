import regex as re
from tqdm import tqdm
from collections import Counter, defaultdict
from multiprocessing import Pool
from cs336_basics.pretokenization_example import find_chunk_boundaries

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
COMPILED_PAT = re.compile(PAT)

def str2bytes(s: str) -> tuple[bytes, ...]:
    return tuple(bytes([b]) for b in s.encode("utf-8"))

def initialize_vocab(
        special_tokens: list[str]
) -> dict[int, bytes]:
    offset = len(special_tokens)
    vocab = {
        i: st.encode("utf-8") for i, st in enumerate(special_tokens)
    }
    for i in range(256):
        vocab[i + offset] = bytes([i])
    return vocab


def split_text_by_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
    if not special_tokens:
        return [text]
    special_tokens_sorted = sorted(special_tokens, key=len, reverse=True)
    pattern = "|".join(re.escape(t) for t in special_tokens_sorted)
    return re.split(pattern, text)


def pre_tokenize(
        text: str,
        special_tokens: list[str]
) -> Counter[tuple[bytes, ...]]:
    pretoken_counter: Counter[tuple[bytes, ...]] = Counter()
    for chunk in split_text_by_special_tokens(text, special_tokens):
        if not chunk:
            continue
        for match in COMPILED_PAT.finditer(chunk):
            pretoken_counter[str2bytes(match.group(0))] += 1
    return pretoken_counter

def pre_tokenize_worker(
        args: tuple[str, list[str], int, int]
) -> Counter[tuple[bytes, ...]]:
    input_path, special_tokens, start, end = args
    with open(input_path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8", errors="ignore")
    return pre_tokenize(text, special_tokens)


def get_most_frequent_pair(pairs_counts: defaultdict[tuple[bytes, bytes], int]) -> tuple[bytes, bytes]:
    return max(pairs_counts.items(), key=lambda x: (x[1], x[0]))[0]


def merge_pair(
        pretoken_counter: Counter[tuple[bytes, ...]],
        pairs_counts: defaultdict[tuple[bytes, bytes], int],
        pair2pretoken: defaultdict[tuple[bytes, bytes], set[tuple[bytes, ...]]],
        most_frequent_pair: tuple[bytes, bytes]
) -> None:
    pretokens = list(pair2pretoken[most_frequent_pair])

    for pt in pretokens:
        count = pretoken_counter.pop(pt)

    # 1. remove pairs affected by pretoken from pair2pretoken and pairs_counts
        for l, r in zip(pt[:-1], pt[1:]):
            pairs_counts[(l, r)] -= count
            if pairs_counts[(l, r)] <= 0:
                del pairs_counts[(l, r)]
            pair2pretoken[(l, r)].discard(pt)
    # 2. build merged pretoken
        new_pretoken = []
        i, n = 0, len(pt)
        while i < n:
            if i + 1 < n and (pt[i], pt[i + 1]) == most_frequent_pair:
                new_pretoken.append(pt[i] + pt[i + 1])
                i += 2
            else:
                new_pretoken.append(pt[i])
                i += 1
        new_pretoken = tuple(new_pretoken)

    # 3. update data structures:
    #   3.1 pretoken_counter
    #   3.2 pairs_counts
    #   3.3 pairs2pretoken
        pretoken_counter[new_pretoken] += count

        for l, r in zip(new_pretoken[:-1], new_pretoken[1:]):
            pairs_counts[(l, r)] += count
            pair2pretoken[(l, r)].add(new_pretoken)

    # 4. remove most_frequent_pair
    pair2pretoken.pop(most_frequent_pair, None)
    pairs_counts.pop(most_frequent_pair, None)











def train_bpe(
        input_path: str,
        vocab_size: int,
        special_tokens: list[str],
        **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    vocab = initialize_vocab(special_tokens)
    merges: list[tuple[bytes, bytes]] = []
    num_processes = kwargs.get("num_processes", 8)

    split_token = special_tokens[0].encode("utf-8") if special_tokens else b"<|endoftext|>"
    with open(input_path, "rb") as f:
        chunk_boundaries = find_chunk_boundaries(f, num_processes, split_token)

    worker_args =[
        (input_path, special_tokens, start, end) for start, end in zip(chunk_boundaries[:-1], chunk_boundaries[1:])
    ]

    pretoken_counter: Counter[tuple[bytes, ...]] = Counter()
    with Pool(processes=num_processes) as pool:
        for pc in pool.map(pre_tokenize_worker, worker_args):
            pretoken_counter.update(pc)

    pairs_counts: defaultdict[tuple[bytes, bytes], int] = defaultdict(int)
    pair2pretoken: defaultdict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = defaultdict(set)

    for pretoken, count in pretoken_counter.items():
        for l, r in zip(pretoken[:-1], pretoken[1:]):
            pairs_counts[(l, r)] += count
            pair2pretoken[(l, r)].add(pretoken)

    num_merges = vocab_size - len(vocab)
    for _ in tqdm(range(num_merges)):
        if not pairs_counts:
            break
        most_frequent_pair =get_most_frequent_pair(pairs_counts)
        vocab[len(vocab)] = most_frequent_pair[0] + most_frequent_pair[1]
        merges.append(most_frequent_pair)
        merge_pair(pretoken_counter, pairs_counts, pair2pretoken, most_frequent_pair)

    return vocab, merges
