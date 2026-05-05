import ast
import collections
import heapq
import os
import time
from multiprocessing import Pool
from typing import Iterable, Iterator

import regex as re

from pretokenization_example import find_chunk_boundaries


def process_chunk(
    args: tuple[str | os.PathLike, int, int, list[str] | None]
) -> dict[tuple[bytes, ...], int]:
    """
    Worker function to process a specific chunk of a file and perform pre-tokenization.

    Args:
        args (tuple): A tuple containing:
            - file_path (str | os.PathLike): The path to the file.
            - start (int): Byte offset to start reading from.
            - end (int): Byte offset to stop reading at.
            - special_tokens (list[str] | None): List of special tokens to preserve.

    Returns:
        dict[tuple[bytes, ...], int]: A dictionary mapping pre-tokenized byte tuples to their counts.
    """
    file_path, start, end, special_tokens = args
    token_counts: dict[tuple[bytes, ...], int] = {}
    
    with open(file_path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")

    delim = "|".join(map(re.escape, special_tokens)) if special_tokens else ""
    chunk = chunk.replace('\r\n', '\n').replace('\r', '\n')
    parts = re.split(f"({delim})", chunk) if delim else [chunk]
    special_set = set(special_tokens) if special_tokens else set()

    for part in parts:
        if part in special_set:
            token_bytes = (part.encode('utf-8'),)
            token_counts[token_bytes] = token_counts.get(token_bytes, 0) + 1
            continue
            
        for token in re.finditer(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""", part):
            token_str = token.group(0)
            token_bytes = tuple(bytes([ch]) for ch in token_str.encode('utf-8'))
            token_counts[token_bytes] = token_counts.get(token_bytes, 0) + 1
            
    return token_counts


def get_num_chunk(file_path: str | os.PathLike, block_size_mb: int = 250) -> int:
    """
    Calculates the number of chunks to split a file into based on a target block size.

    Args:
        file_path (str | os.PathLike): The path to the target file.
        block_size_mb (int, optional): The target block size in Megabytes. Defaults to 250.

    Returns:
        int: The calculated number of chunks (at least 1).
    """
    file_size = os.path.getsize(file_path)          
    block_size = block_size_mb * 1024 * 1024       
    return max(1, (file_size + block_size - 1) // block_size)


def pre_tokenization(
    file_path: str | os.PathLike, 
    special_tokens: list[str] | None = None
) -> dict[tuple[bytes, ...], int]:
    """
    Performs parallel pre-tokenization on a large text file.

    Args:
        file_path (str | os.PathLike): Path to the input dataset file.
        special_tokens (list[str] | None, optional): Special tokens to preserve. Defaults to None.

    Returns:
        dict[tuple[bytes, ...], int]: Global counts of all pre-tokenized base byte tuples.
    """
    token_counts: dict[tuple[bytes, ...], int] = {}
    
    with open(file_path, "rb") as f:
        num_chunk = get_num_chunk(file_path) 
        print(f"分割文件为 {num_chunk} 个块")
        special_token = b"<|endoftext|>" if special_tokens and "<|endoftext|>" in special_tokens else b"\n"
        boundaries = find_chunk_boundaries(f, num_chunk, special_token)
        
    def gen_args() -> Iterator[tuple[str | os.PathLike, int, int, list[str] | None]]:
        for i in range(len(boundaries) - 1):
            yield (file_path, boundaries[i], boundaries[i + 1], special_tokens)
    
    with Pool(processes=4) as pool:
        chunk_results = pool.imap_unordered(process_chunk, gen_args())
        cnt = 0
        for chunk_token_counts in chunk_results:
            cnt += 1
            print(f"已完成 {cnt} 个块的预分词")
            for token, count in chunk_token_counts.items():
                token_counts[token] = token_counts.get(token, 0) + count

    return token_counts


def get_pair_counts(
    token_counts: dict[tuple[bytes, ...], int]
) -> dict[tuple[bytes, bytes], int]:
    """Calculates the frequencies of adjacent byte pairs."""
    pair_counts: dict[tuple[bytes, bytes], int] = {}
    for token, count in token_counts.items():
        for i in range(len(token) - 1):
            pair = (token[i], token[i+1])
            pair_counts[pair] = pair_counts.get(pair, 0) + count
    return pair_counts


def get_pair_to_tokens(
    token_counts: dict[tuple[bytes, ...], int]
) -> dict[tuple[bytes, bytes], set[tuple[bytes, ...]]]:
    """Maps adjacent byte pairs to the set of tokens containing them."""
    pair_to_tokens: dict[tuple[bytes, bytes], set[tuple[bytes, ...]]] = collections.defaultdict(set)
    for token, count in token_counts.items():
        for i in range(len(token) - 1):
            pair = (token[i], token[i+1])
            pair_to_tokens[pair].add(token)
    return pair_to_tokens


class MergeItem:
    """Helper class for managing priority queue items in BPE merge step."""
    
    def __init__(self, count: int, pair: tuple[bytes, bytes]):
        self.count = count
        self.pair = pair
    
    def __lt__(self, other: "MergeItem") -> bool:
        if self.count != other.count:
            return self.count > other.count
        return self.pair > other.pair


def merge(
    token_counts: dict[tuple[bytes, ...], int], 
    vocab: dict[int, bytes], 
    merges: list[tuple[bytes, bytes]], 
    vocab_size: int
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Executes the core Byte Pair Encoding (BPE) merge iterations.

    Args:
        token_counts (dict): Initial pre-token counts.
        vocab (dict): Initialized vocabulary containing base bytes and special tokens.
        merges (list): Empty or existing list to record merge rules.
        vocab_size (int): Target total vocabulary size.

    Returns:
        tuple[dict, list]: Updated vocabulary mapping and an ordered list of merge rules.
    """
    pair_counts = get_pair_counts(token_counts)
    pair_to_tokens = get_pair_to_tokens(token_counts)
    now_tokens = {token: token for token in token_counts}

    heap = [MergeItem(count, pair) for pair, count in pair_counts.items()]
    heapq.heapify(heap)
    
    merge_count = 0
    start_time = time.time()
    
    while len(vocab) < vocab_size:
        if len(heap) == 0:
            break
            
        item = heapq.heappop(heap)
        count, pair = item.count, item.pair
        
        if count != pair_counts.get(pair):
            continue
            
        merge_pair = pair[0] + pair[1]
        vocab[len(vocab)] = merge_pair
        merges.append(pair)
        pair_counts[pair] = 0
        
        tokens = pair_to_tokens.get(pair)
        if not tokens:
            continue
            
        for token in tokens:
            now_token = now_tokens.get(token)
            if not now_token:
                continue
                
            flag = True
            while flag:
                flag = False
                for i in range(len(now_token) - 1):
                    if now_token[i] == pair[0] and now_token[i+1] == pair[1]:
                        if i > 0:
                            prev_pair = (now_token[i-1], now_token[i])
                            new_pair_left = (now_token[i-1], merge_pair)
                            pair_counts[prev_pair] = pair_counts.get(prev_pair, 0) - token_counts[token]
                            pair_counts[new_pair_left] = pair_counts.get(new_pair_left, 0) + token_counts[token]
                            pair_to_tokens[new_pair_left].add(token)
                            heapq.heappush(heap, MergeItem(pair_counts[prev_pair], prev_pair))
                            heapq.heappush(heap, MergeItem(pair_counts[new_pair_left], new_pair_left))
                        
                        if i + 2 < len(now_token):
                            next_pair = (now_token[i+1], now_token[i+2])
                            new_pair_right = (merge_pair, now_token[i+2])
                            pair_counts[next_pair] = pair_counts.get(next_pair, 0) - token_counts[token]
                            pair_counts[new_pair_right] = pair_counts.get(new_pair_right, 0) + token_counts[token]
                            pair_to_tokens[new_pair_right].add(token) 
                            heapq.heappush(heap, MergeItem(pair_counts.get(next_pair, 0), next_pair))
                            heapq.heappush(heap, MergeItem(pair_counts.get(new_pair_right, 0), new_pair_right))
                        
                        now_token = now_token[:i] + (merge_pair,) + now_token[i+2:]
                        flag = True
                        break
            now_tokens[token] = now_token
            
        merge_count += 1
        end_time = time.time()
        if merge_count % 1000 == 0:
            print(f"第 {merge_count} 次合并耗时 {end_time - start_time:.2f} 秒")

    return vocab, merges


def init_vocab(special_tokens: list[str] | None = None) -> dict[int, bytes]:
    """Initializes the base vocabulary with 256 byte values and special tokens."""
    vocab: dict[int, bytes] = {}
    for i in range(256):
        vocab[i] = bytes([i])
    for special_token in special_tokens or []:
        vocab[len(vocab)] = special_token.encode('utf-8')
    return vocab


def bpe_training(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str] | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Main pipeline to train a Byte Pair Encoding (BPE) tokenizer.

    Args:
        input_path (str | os.PathLike): The corpus file to train on.
        vocab_size (int): The target vocabulary size.
        special_tokens (list[str] | None, optional): Tokens to avoid splitting. Defaults to None.

    Returns:
        tuple: Trained vocabulary and merge rules.
    """
    print("开始训练 BPE 词典...")

    start_time = time.time()
    vocab = init_vocab(special_tokens)
    end_time = time.time()
    print(f"初始化词典耗时 {end_time - start_time:.2f} 秒")

    start_time = time.time()
    token_counts = pre_tokenization(input_path, special_tokens)
    end_time = time.time()
    print(f"预分词耗时 {end_time - start_time:.2f} 秒")

    merges: list[tuple[bytes, bytes]] = []
    merge_num = vocab_size - len(vocab)
    if merge_num < 0:
        raise ValueError(f"vocab_size ({vocab_size}) 太小，无法容纳 256 个基础字节和 {len(special_tokens)} 个特殊 token")

    start_time = time.time()
    vocab, merges = merge(token_counts, vocab, merges, vocab_size)
    end_time = time.time()
    print(f"合并 token 对耗时 {end_time - start_time:.2f} 秒")

    return vocab, merges


class BPETokenizer:
    """
    A tokenizer utilizing Byte Pair Encoding (BPE) to encode and decode text.

    Args:
        vocab (dict[int, bytes]): Mapping of token IDs to byte sequences.
        merges (list[tuple[bytes, bytes]]): Ordered list of byte-pair merge rules.
        special_tokens (list[str] | None, optional): List of special tokens to preserve during encoding.
    """
    
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.vocab = vocab
        self.special_tokens = sorted(special_tokens, key=lambda x: (-len(x), x)) if special_tokens else []
        self.vocab_bytes_to_int = {v: k for k, v in vocab.items()}
        self.merge_ranks = {pair: idx for idx, pair in enumerate(merges)}

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,  
        merges_filepath: str | os.PathLike,  
        special_tokens: list[str] | None = None,
    ) -> "BPETokenizer":
        """Instantiates a tokenizer by loading vocabulary and merges from text files."""
        with open(vocab_filepath, 'r', encoding='utf-8') as f:
            vocab: dict[int, bytes] = {}
            for line in f:
                idx_str, token = line.strip().split('\t')
                vocab[int(idx_str)] = ast.literal_eval(token)
                
        with open(merges_filepath, 'r', encoding='utf-8') as f:
            merges: list[tuple[bytes, bytes]] = []
            for line in f:
                token1, token2 = line.strip().split('\t')
                merges.append((ast.literal_eval(token1), ast.literal_eval(token2)))
                
        return cls(vocab, merges, special_tokens)
        
    def encode(self, text: str) -> list[int]:
        """Encodes a string into a list of token IDs."""
        result: list[int] = []
        delim = "|".join(map(re.escape, self.special_tokens)) if self.special_tokens else ""
        parts = re.split(f"({delim})", text) if delim else [text]
        
        for part in parts:
            if part in self.special_tokens:
                result.append(self.vocab_bytes_to_int[part.encode('utf-8')])
            else:
                for token in re.finditer(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""", part):
                    token_bytes = tuple(bytes([ch]) for ch in token.group(0).encode('utf-8'))
                    while True:
                        best_i = None
                        best_rank = None
                        for i in range(len(token_bytes) - 1):
                            pair = (token_bytes[i], token_bytes[i + 1])
                            rank = self.merge_ranks.get(pair)
                            if rank is not None and (best_rank is None or rank < best_rank):
                                best_rank = rank
                                best_i = i
                        if best_i is None:
                            break
                        merged = token_bytes[best_i] + token_bytes[best_i + 1]
                        token_bytes = token_bytes[:best_i] + (merged,) + token_bytes[best_i + 2:]
                        
                    for token_byte in token_bytes:
                        token_id = self.vocab_bytes_to_int.get(token_byte)
                        if token_id is not None:
                            result.append(token_id)
                        else:
                            raise ValueError(f"Token {token_byte} 不在词典中")
        return result

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Encodes an iterable stream of strings into token IDs."""
        for line in iterable:
            ids = self.encode(line)
            yield from ids

    def decode(self, tokens: list[int]) -> str:
        """Decodes a list of token IDs back into a string representation."""
        result_bytes = b''.join(self.vocab[token] for token in tokens)
        result_str = result_bytes.decode('utf-8', errors="replace")
        return result_str


if __name__ == "__main__":
    _file_path = 'data/owt_train.txt'
    _vocab_size = 32000
    _special_tokens = None
    
    _vocab, _merges = bpe_training(_file_path, _vocab_size, _special_tokens)

    with open('vocab_train_on_owt.txt', 'w', encoding='utf-8') as f:
        for _idx, _token in _vocab.items():
            f.write(f"{_idx}\t{repr(_token)}\n")

    with open('merges_train_on_owt.txt', 'w', encoding='utf-8') as f:
        for _pair in _merges:
            f.write(f"{repr(_pair[0])}\t{repr(_pair[1])}\n")