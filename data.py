"""
Streaming FineWeb-Edu (sample-10BT) data loader.
Downloads a clean slice once, tokenizes with GPT-2 BPE (tiktoken),
and saves train.bin + val.bin as compact uint16 numpy arrays so all
models in our race train and evaluate on the EXACT same tokens.
"""

import os
import time
import numpy as np
import tiktoken
from datasets import load_dataset


def prepare_fineweb_edu(
    out_dir: str = "data_fineweb_edu",
    train_tokens: int = 25_000_000,
    val_tokens: int = 1_000_000,
):
    os.makedirs(out_dir, exist_ok=True)
    train_path = os.path.join(out_dir, f"train_{train_tokens}.bin")
    val_path = os.path.join(out_dir, f"val_{val_tokens}.bin")

    if os.path.exists(train_path) and os.path.exists(val_path):
        print(f"[data] Using cached FineWeb-Edu slices in {out_dir}")
        return train_path, val_path

    t0 = time.time()
    print(f"[data] Streaming HuggingFaceFW/fineweb-edu (sample-10BT)...")
    print(f"[data] Target: {train_tokens:,} train tokens + {val_tokens:,} val tokens")

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)

    total_needed = train_tokens + val_tokens
    buf = np.empty(total_needed, dtype=np.uint16)
    pos = 0
    docs = 0

    for row in ds:
        ids = enc.encode_ordinary(row["text"])
        ids.append(eot)
        n = min(len(ids), total_needed - pos)
        buf[pos : pos + n] = ids[:n]
        pos += n
        docs += 1
        if pos >= total_needed:
            break

    # Put the first val_tokens aside as unseen validation, rest as train
    val_arr = buf[:val_tokens]
    train_arr = buf[val_tokens:total_needed]

    val_arr.tofile(val_path)
    train_arr.tofile(train_path)

    dt = time.time() - t0
    print(f"[data] Tokenized {docs:,} FineWeb-Edu docs ({total_needed:,} tokens) in {dt:.1f}s")
    print(f"[data] Saved {train_path} ({os.path.getsize(train_path)/1e6:.1f} MB) and {val_path}")
    return train_path, val_path


if __name__ == "__main__":
    # Quick local smoke test: 50k train + 10k val tokens
    tr, va = prepare_fineweb_edu(out_dir="data_smoke", train_tokens=50_000, val_tokens=10_000)
    enc = tiktoken.get_encoding("gpt2")
    sample = np.fromfile(va, dtype=np.uint16)[:60].tolist()
    print("\n--- Sample decoded FineWeb-Edu validation text ---")
    print(enc.decode(sample))
    print("--------------------------------------------------")
    print("STEP 2 SMOKE TEST PASSED!")
