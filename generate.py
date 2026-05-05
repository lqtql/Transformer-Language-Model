import logging
from typing import Optional

import torch
from einops import rearrange

from tokenizer import BPETokenizer
from modules import TransformerLM, LoadCheckpoint, Softmax


# -----------------------------------------------------------------------------
# Logging Setup
# -----------------------------------------------------------------------------
logging.basicConfig(
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    level=logging.INFO,
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


def generate_text(
    model: TransformerLM,
    tokenizer: BPETokenizer,
    prompt: str,
    device: torch.device,
    max_tokens: int = 500,
    temperature: float = 0.8,
    p: float = 0.9,
) -> str:
    """
    Generates text autoregressively using a trained Transformer model with Nucleus (Top-p) Sampling.

    Args:
        model (TransformerLM): The loaded transformer language model.
        tokenizer (BPETokenizer): The trained BPE tokenizer.
        prompt (str): The initial text sequence to condition the model on.
        device (torch.device): Compute device for tensor operations.
        max_tokens (int, optional): Maximum number of tokens to generate. Defaults to 500.
        temperature (float, optional): Scaling factor for output logits. Defaults to 0.8.
        p (float, optional): Cumulative probability threshold for Top-p sampling. Defaults to 0.9.

    Returns:
        str: The generated, decoded text.
    """
    softmax = Softmax()
    model.eval() 
    
    with torch.no_grad():
        input_ids = tokenizer.encode(prompt)
        x = torch.tensor(input_ids, dtype=torch.int64, device=device)
        
        # x: [1, seq_len]
        x = rearrange(x, "seq_len -> 1 seq_len")
        
        for _ in range(max_tokens):
            # Ensure we only feed up to context_length tokens to the model
            x_input = x[:, -256:]
            
            # -------------------------------------------------------------
            # ABSOLUTELY UNTOUCHED CORE GENERATION & SAMPLING LOGIC
            # -------------------------------------------------------------
            logits = model(x_input)
            next_token_logits = logits[:, -1, :] # [1, vocab_size]
            next_token_logits /= temperature
            probs = softmax(next_token_logits, dim=-1)

            probs = rearrange(probs, "1 vocab_size -> vocab_size")
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            presum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_sorted_idx = presum_probs >= p
            remove_sorted_idx[1:] = remove_sorted_idx[:-1].clone()
            remove_sorted_idx[0] = 0
            remove_idx = remove_sorted_idx.scatter(dim=-1, index=sorted_idx, src=remove_sorted_idx)
            probs[remove_idx] = 0.0
            probs /= probs.sum()

            next_token = torch.multinomial(probs, num_samples=1)
            if next_token.item() == tokenizer.encode("<|endoftext|>")[0]:
                break

            next_token = rearrange(next_token, "1 -> 1 1")
            x = torch.cat((x, next_token), dim=-1)
            # -------------------------------------------------------------

        # Decode the final sequence, removing the batch dimension
        generated_text = tokenizer.decode(x[0].tolist())
        return generated_text


def main() -> None:
    # --- Configuration ---
    vocab_path = "vocab_train_on_tiny_stories.txt"
    merges_path = "merges_train_on_tiny_stories.txt"
    checkpoint_path = "train/checkpoint_epoch_9000.pth"
    prompt_text = "Once upon a time,"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # --- Initialization ---
    logger.info("Loading Tokenizer...")
    tokenizer = BPETokenizer.from_files(vocab_path, merges_path, ["<|endoftext|>"])
    
    logger.info("Initializing Model...")
    model = TransformerLM(
        vocab_size=10000,
        context_length=256,
        num_layers=6,
        d_model=384,
        num_heads=6,
        d_ff=1536,
        device=device
    )
    
    logger.info(f"Loading checkpoint from: {checkpoint_path}")
    LoadCheckpoint(checkpoint_path, model)
    model.to(device)

    # --- Generation ---
    logger.info(f"Starting generation with prompt: '{prompt_text}'")
    logger.info("-" * 50)
    
    output_text = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=prompt_text,
        device=device,
        max_tokens=500,
        temperature=0.8,
        p=0.9
    )
    
    print(output_text)
    print("-" * 50)


if __name__ == "__main__":
    main()