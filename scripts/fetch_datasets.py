#!/usr/bin/env python3
import argparse
from pathlib import Path
from datasets import load_dataset

SOURCES = [
    ("ParsBench/PersianSyntheticQA", None, "train"),
    ("Heydaritoday/Persian-Synthetic-Instruct", None, "train"),
]

def pick(record, keys):
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="datasets/train.txt")
    parser.add_argument("--max-examples", type=int, default=100000)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    seen = set()
    with output.open("w", encoding="utf-8") as target:
        for repo, config, split in SOURCES:
            print(f"Downloading {repo}...")
            dataset = load_dataset(repo, config, split=split) if config else load_dataset(repo, split=split)
            for row in dataset:
                instruction = pick(row, ["instruction", "question", "prompt", "query", "input"])
                answer = pick(row, ["output", "answer", "response", "completion", "chosen"])
                if not instruction or not answer:
                    continue
                sample = f"### User:\n{instruction}\n### Assistant:\n{answer}\n\n"
                if sample in seen:
                    continue
                seen.add(sample)
                target.write(sample)
                count += 1
                if count >= args.max_examples:
                    break
            print(f"Collected {count} examples")
            if count >= args.max_examples:
                break
    print(f"Wrote {count} examples to {output}")

if __name__ == "__main__":
    main()
