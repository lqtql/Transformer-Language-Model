import os
import numpy as np

from tokenizer import BPETokenizer
from pretokenization_example import find_chunk_boundaries


def get_num_chunk(file_path: str | os.PathLike, block_size_mb: int = 250) -> int:
    """
    Calculates the required number of chunks based on a target block size.

    Args:
        file_path (str | os.PathLike): The file to be chunked.
        block_size_mb (int, optional): Size in MB for each chunk. Defaults to 250.

    Returns:
        int: The number of chunks.
    """
    file_size = os.path.getsize(file_path)          
    block_size = block_size_mb * 1024 * 1024       
    return max(1, (file_size + block_size - 1) // block_size)


if __name__ == "__main__":
    # --- Configuration ---
    vocab_path: str = "vocab_train_on_tiny_stories.txt"
    merges_path: str = "merges_train_on_tiny_stories.txt"
    special_tokens: list[str] = ["<|endoftext|>"]
    
    input_path: str = "data/TinyStoriesV2-GPT4-train.txt"
    output_path: str = "tiny_stories_train_tokens.bin"

    # --- Initialization ---
    tokenizer = BPETokenizer.from_files(vocab_path, merges_path, special_tokens)

    # --- Tokenization Pipeline ---
    with open(input_path, "rb") as f, open(output_path, "ab") as out_f:
        out_f.truncate(0)  # Clear the output file to ensure clean write

        num_chunk = get_num_chunk(input_path) 
        special_token = b"<|endoftext|>" if special_tokens and "<|endoftext|>" in special_tokens else b"\n"
        
        # Determine chunk boundaries for safe loading
        boundaries = find_chunk_boundaries(f, num_chunk, special_token)

        total_tokens = 0
        for i in range(len(boundaries) - 1):
            start, end = boundaries[i], boundaries[i + 1]
            f.seek(start)
            
            # Read, decode, and tokenize chunk
            text = f.read(end - start).decode("utf-8", errors="ignore")
            tokens = tokenizer.encode(text)
            
            # Cast to uint16 array for efficient binary storage
            tokens_np = np.array(tokens, dtype=np.uint16)
            tokens_np.tofile(out_f)
            
            total_tokens += len(tokens)
            print(f"Chunk {i + 1}/{len(boundaries) - 1}: {len(tokens)} tokens, total so far: {total_tokens} tokens")

    print(f"成功保存 {total_tokens} 个 tokens 到二进制文件。")