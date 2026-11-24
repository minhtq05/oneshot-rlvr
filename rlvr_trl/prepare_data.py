"""Load the paper's verl parquet files as a TRL-ready dataset with columns {prompt, ground_truth}.

`prompt` stays conversational ([{"role": "user", "content": ...}]) so TRL renders it with
`tokenizer.apply_chat_template`, which is what verl's RLHFDataset does. `ground_truth` is lifted out of
`reward_model` so TRL passes it to the reward functions as a keyword argument.

CLI: python -m rlvr_trl.prepare_data <parquet> [--tokenizer Qwen/Qwen2.5-Math-1.5B]
prints the row count, a rendered prompt, and the prompt-length stats.
"""

from __future__ import annotations

import argparse

from datasets import Dataset, load_dataset


def load_train_dataset(parquet_path: str) -> Dataset:
    ds = load_dataset("parquet", data_files=parquet_path, split="train")

    def _convert(row):
        return {
            "prompt": [{"role": m["role"], "content": m["content"]} for m in row["prompt"]],
            "ground_truth": str(row["reward_model"]["ground_truth"]),
        }

    return ds.map(_convert, remove_columns=ds.column_names)


def prompt_token_lengths(ds: Dataset, tokenizer) -> list[int]:
    return [
        len(tokenizer.apply_chat_template(p, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"])
        for p in ds["prompt"]
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet")
    ap.add_argument("--tokenizer", default=None)
    args = ap.parse_args()

    ds = load_train_dataset(args.parquet)
    print(ds)
    print("first row:", ds[0])
    print("unique prompts:", len(set(r[0]["content"] for r in ds["prompt"])))
    if args.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        print("rendered prompt:\n" + tok.apply_chat_template(ds[0]["prompt"], add_generation_prompt=True, tokenize=False))
        lens = prompt_token_lengths(ds, tok)
        print(f"prompt tokens: min={min(lens)} max={max(lens)} mean={sum(lens) / len(lens):.1f}")


if __name__ == "__main__":
    main()
