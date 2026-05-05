import os
from typing import BinaryIO


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunks a file into parts that can be processed independently.
    
    This function finds byte offset boundaries uniformly spaced across the file, 
    but adjusts them to land exactly after a specified delimiter (special token). 
    May return fewer chunks than requested if boundaries overlap.

    Args:
        file (BinaryIO): The open binary file stream to chunk.
        desired_num_chunks (int): The target number of chunks.
        split_special_token (bytes): The bytes sequence representing the delimiter token.

    Returns:
        list[int]: A sorted, unique list of byte offsets representing chunk boundaries.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries: list[int] = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at + len(split_special_token)
                break
                
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


if __name__ == "__main__":
    # Note: This is placeholder example usage.
    # To execute, replace `...` with an actual file path string.
    
    ## Usage Example
    pass
    # with open(..., "rb") as f:
    #     num_processes = 4
    #     boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
    #
    #     # Serial implementation logic outline
    #     for start, end in zip(boundaries[:-1], boundaries[1:]):
    #         f.seek(start)
    #         chunk = f.read(end - start).decode("utf-8", errors="ignore")
    #         # Run pre-tokenization on your chunk and store the counts for each pre-token