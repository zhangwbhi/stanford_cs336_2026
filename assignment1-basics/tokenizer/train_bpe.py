import regex as re
from tqdm import tqdm
from queue import Empty
from collections import Counter
from multiprocessing import Queue, Manager, Process
from cs336_basics.pretokenization_example import find_chunk_boundaries

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def str2bytes(s: str) -> tuple[bytes, ...]:
    return tuple(bytes([b]) for b in s.encode("utf-8"))

def convert_special_tokens_to_bytes(
        special_tokens: list[str]
) -> list[bytes]:
    return [
        st.encode("utf-8") for st in special_tokens
    ]

def initialize_vocab(
        special_tokens: list[bytes]
) -> dict[int, bytes]:


    vocab = {
        i + len(special_tokens): bytes([i]) for i in range(256)
    }

    for i, st in enumerate(special_tokens):
        vocab[i] = st

    return vocab


def split_text_by_special_tokens(
        text: str,
        special_tokens: list[str],
) -> list[str]:
    if len(special_tokens) == 0:
        return [text]
    special_tokens_sorted = sorted(
        special_tokens, key=len, reverse=True
    )
    pattern = "|".join(re.escape(t) for t in special_tokens_sorted)
    return re.split(f"({pattern})", text)

def update_pair2pretoken(
        pretoken: tuple[bytes],
        pair2pretoken: dict[tuple[bytes], set[tuple[bytes]]]
) -> None:
    for l, r in zip(pretoken[:-1], pretoken[1:]):
        pair2pretoken[(l, r)].add(pretoken)



def pre_tokenize(
        text: str,
        special_tokens: list[str],
) -> tuple[Counter[tuple[bytes], int], dict[tuple[bytes], set[tuple[bytes]]]]:
    pretoken_counter = Counter()
    pair2pretoken = dict()
    chunks = split_text_by_special_tokens(text, special_tokens)
    for chunk in chunks:
        for match in re.finditer(PAT, chunk):
            pretoken = str2bytes(match.group(0))
            pretoken_counter[pretoken] += 1
            update_pair2pretoken(pair2pretoken, pretoken)

    return pretoken_counter, pair2pretoken







def get_most_frequent_pair(pairs_counts: dict[tuple[bytes], int]):
    return max(pairs_counts.items(), key=lambda x: (x[1], x[0]))[0]

def pre_tokenize_worker(
        input_path: str,
        special_tokens: list[str],
        start: int,
        end: int,
        queue: Queue
):
    with open(input_path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8", errors="ignore")

    pretoken_counter, pair2pretoken = pre_tokenize(text, special_tokens)
    queue.put((pretoken_counter, pair2pretoken))


def merge_pair(pretoken_counter: Counter, pairs_counts: dict[tuple[bytes], int], pair2pretoken: dict[tuple[bytes], set[tuple[bytes]]], most_frequent_pair: tuple[bytes]) -> None:
    for pretoken in pair2pretoken[most_frequent_pair]:
        num_pretoken = pretoken_counter[pretoken]
        new_pretoken = []
        i = 0
        while i < len(pretoken):
            if i < len(pretoken) - 1 and (pretoken[i], pretoken[i + 1]) == most_frequent_pair:
                    if len(new_pretoken) > 0:
                        pre_pair = (new_pretoken[-1], pretoken[i])
                        pairs_counts[pre_pair] -= num_pretoken
                        updated_pre_pair = (new_pretoken[-1], most_frequent_pair[0] + most_frequent_pair[1])
                        pairs_counts[updated_pre_pair] = pairs_counts.get(updated_pre_pair, 0) + num_pretoken
                    if i + 2 < len(pretoken):
                        post_pair = (pretoken[i + 1], pretoken[i + 1])
                        pairs_counts[post_pair] -= num_pretoken
                        updated_post_pair = (most_frequent_pair[0] + most_frequent_pair[1], pretoken[i + 2])
                        pairs_counts[updated_post_pair] = pairs_counts.get(updated_post_pair, 0) + num_pretoken
                    new_pretoken.append(most_frequent_pair[0] + most_frequent_pair[1])
                    i += 2
            else:
                new_pretoken.append(pretoken[i])
                i += 1
        new_pretoken = tuple(new_pretoken)
        for l, r in zip(new_pretoken[:-1], new_pretoken[1:]):
            pair2pretoken[(l, r)].add(new_pretoken)
    del pair2pretoken[most_frequent_pair]
    del pairs_counts[most_frequent_pair]



def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str], **kwargs,) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    special_tokens_bytes = convert_special_tokens_to_bytes(special_tokens)
    vocab = initialize_vocab(special_tokens_bytes)

    merges: list[tuple[bytes, bytes]] = []

    with open(input_path, "rb") as f:
        chunk_boundaries = find_chunk_boundaries(f, kwargs.get("num_processes", 8), b"<|endoftext|>")

    manager = Manager()
    queue = manager.Queue()
    processes = []

    for start, end in zip(chunk_boundaries[:-1], chunk_boundaries[1:]):
        p = Process(
            target=pre_tokenize_worker,
            args=(input_path, special_tokens, start, end, queue)
        )


    pretoken_counter = Counter()
    pair2pretoken = dict()

    for _ in range(len(processes)):
        try:
            pc, p2p = queue.get(timeout=20)
            pretoken_counter += pc
            pair2pretoken = {
                p: pair2pretoken.get(p, set()) | p2p.get(p, set())
                for p in pair2pretoken.keys() | p2p.keys()
            }

        except Empty:
            print("WARNING: one or more subprocesses returned NO results!")

    pairs_counts = {
        sum(pretoken_counter[pretoken] for pretoken in pair2pretoken[p]) for p in pair2pretoken
    }

    for _ in tqdm(range(vocab_size - len(vocab))):
        most_frequent_pair = get_most_frequent_pair(pairs_counts)
        vocab[most_frequent_pair[0] + most_frequent_pair[1]] = len(vocab)
        merges.append(most_frequent_pair)
        merge_pair(pretoken_counter, pairs_counts, pair2pretoken, most_frequent_pair)


    return vocab, merges











