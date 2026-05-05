import argparse
import logging
import os
import time

import numpy as np
import torch
from numpy.typing import NDArray

from modules import (
    AdamW, 
    CrossEntropy, 
    DataLoading, 
    TransformerLM, 
    SaveCheckpoint, 
    LearningRateSchedule, 
    GradientClipping
)

# -----------------------------------------------------------------------------
# Logging Setup
# -----------------------------------------------------------------------------
logging.basicConfig(
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    level=logging.INFO,
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


def get_args() -> argparse.Namespace:
    """
    Parses command-line arguments for training configuration.
    Grouped into Data, Model, Optimization, and Logging for clarity.
    """
    parser = argparse.ArgumentParser(
        description="Train a Transformer Language Model from Scratch.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # 1. Data & I/O
    data_group = parser.add_argument_group("Data & I/O Configuration")
    data_group.add_argument("--train_data", type=str, required=True, help="Path to training data memory-mapped file.")
    data_group.add_argument("--valid_data", type=str, required=True, help="Path to validation data memory-mapped file.")
    data_group.add_argument("--checkpoint_dir", type=str, default="train", help="Directory to save checkpoints.")

    # 2. Model Architecture
    model_group = parser.add_argument_group("Model Architecture")
    model_group.add_argument("--vocab_size", type=int, default=10000, help="Vocabulary size.")
    model_group.add_argument("--context_length", type=int, default=256, help="Maximum sequence length (context window).")
    model_group.add_argument("--num_layers", type=int, default=6, help="Number of Transformer blocks.")
    model_group.add_argument("--d_model", type=int, default=384, help="Embedding dimension size.")
    model_group.add_argument("--num_heads", type=int, default=6, help="Number of attention heads.")
    model_group.add_argument("--d_ff", type=int, default=1536, help="Feed-forward network hidden dimension.")

    # 3. Training & Optimization
    optim_group = parser.add_argument_group("Optimization")
    optim_group.add_argument("--batch_size", type=int, default=64, help="Batch size per forward pass.")
    optim_group.add_argument("--max_iters", type=int, default=10000, help="Total number of training iterations.")
    optim_group.add_argument("--max_lr", type=float, default=5e-4, help="Maximum learning rate after warmup.")
    optim_group.add_argument("--min_lr", type=float, default=5e-5, help="Minimum learning rate at the end of cosine decay.")
    optim_group.add_argument("--warmup_iters", type=int, default=500, help="Number of iterations for learning rate warmup.")
    optim_group.add_argument("--weight_decay", type=float, default=0.0, help="Weight decay for AdamW optimizer.")
    optim_group.add_argument("--grad_clip", type=float, default=1.0, help="Maximum gradient norm for clipping.")

    # 4. Evaluation, Logging & System
    sys_group = parser.add_argument_group("Logging & System")
    sys_group.add_argument("--eval_interval", type=int, default=500, help="Iterations between evaluations and checkpointing.")
    sys_group.add_argument("--eval_iters", type=int, default=20, help="Number of batches to evaluate on validation set.")
    sys_group.add_argument("--seed", type=int, default=1124, help="Random seed for reproducibility.")

    return parser.parse_args()


# -----------------------------------------------------------------------------
# Main Training Loop
# -----------------------------------------------------------------------------
def main() -> None:
    """
    Main entry point for training the Transformer Language Model.
    Handles configuration parsing, dataset loading, and the mixed-precision training loop.
    """
    args = get_args()

    # Ensure checkpoint directory exists
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Set random seeds for reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    logger.info("Initializing datasets...")
    train_tokens: NDArray = np.memmap(args.train_data, dtype=np.uint16, mode="r")
    val_tokens: NDArray = np.memmap(args.valid_data, dtype=np.uint16, mode="r")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using compute device: {device}")

    # Model Configuration based on parsed arguments
    logger.info("Initializing Model Architecture...")
    model = TransformerLM(
        vocab_size=args.vocab_size, 
        context_length=args.context_length, 
        num_layers=args.num_layers, 
        d_model=args.d_model, 
        num_heads=args.num_heads, 
        d_ff=args.d_ff, 
        device=device
    )
    model.to(device)
    
    loss_fn = CrossEntropy()
    optim = AdamW(model.parameters(), lr=args.max_lr, weight_decay=args.weight_decay)

    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    logger.info("Starting training loop...")

    start_time = time.time()
    for i in range(args.max_iters):
        # Update learning rate using Cosine Decay with Warmup
        lr: float = LearningRateSchedule(
            it=i, 
            max_learning_rate=args.max_lr, 
            min_learning_rate=args.min_lr, 
            warmup_iters=args.warmup_iters, 
            cosine_cycle_iters=args.max_iters
        )
        for group in optim.param_groups:
            group["lr"] = lr

        inputs, targets = DataLoading(train_tokens, args.batch_size, args.context_length, device)
        
        # Mixed precision forward pass
        with torch.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu', dtype=torch.bfloat16):
            logits = model(inputs)
            # logits_flat: [(batch_size * seq_len), vocab_size]
            logits_flat = logits.view(-1, logits.size(-1))
            # targets_flat: [(batch_size * seq_len)]
            targets_flat = targets.view(-1)
            loss = loss_fn(logits_flat, targets_flat)

        # -------------------------------------------------------------
        # ABSOLUTELY UNTOUCHED CORE OPTIMIZATION LOGIC
        # -------------------------------------------------------------
        optim.zero_grad()
        loss.backward()
        GradientClipping(model.parameters(), args.grad_clip)
        optim.step()
        # -------------------------------------------------------------

        # Evaluation and Checkpointing
        if i % args.eval_interval == 0 or i == args.max_iters - 1:
            end_time = time.time()
            logger.info(f"Iteration {i:05d}/{args.max_iters} | LR: {lr:.2e} | Train Loss: {loss.item():.4f} | Time: {end_time - start_time:.2f}s")
            
            ckpt_path = os.path.join(args.checkpoint_dir, f"checkpoint_epoch_{i:04d}.pth")
            SaveCheckpoint(model, optim, i, ckpt_path)

            model.eval()
            with torch.no_grad():
                loss_sum = 0.0
                for _ in range(args.eval_iters):
                    val_inputs, val_targets = DataLoading(val_tokens, args.batch_size, args.context_length, device)
                    val_logits = model(val_inputs)
                    val_logits_flat = val_logits.view(-1, val_logits.size(-1))
                    val_targets_flat = val_targets.view(-1)
                    val_loss = loss_fn(val_logits_flat, val_targets_flat)
                    loss_sum += val_loss.item()
                
                avg_loss = loss_sum / args.eval_iters
                logger.info(f"Iteration {i:05d}/{args.max_iters} | Validation Loss: {avg_loss:.4f}")

            model.train()
            start_time = time.time() # Reset timer for next interval

    logger.info("Training completed successfully.")

if __name__ == "__main__":
    main()