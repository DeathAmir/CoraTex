#!/usr/bin/env python3
import argparse
from pathlib import Path
from datasets import load_dataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="datasets/train.txt")
    parser.add_argument("--max-examples", type=int, default=100000)
    parser.add_argument("--languages", default="en,fa,de")
    args = parser.parse_args()
    languages = {item.strip() for item in args.languages.split(",") if item.strip()}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    seen = set()
    with output.open("w", encoding="utf-8") as target:
        print("Downloading human-written OpenAssistant OASST1 (Apache-2.0)...")
        dataset = load_dataset("OpenAssistant/oasst1", split="train")
        for row in dataset:
            language = row.get("lang", "")
            text = row.get("text", "")
            role = row.get("role", "message")
            if language not in languages or not isinstance(text, str) or not text.strip():
                continue
            sample = f"### {role} ({language}):\n{text.strip()}\n\n"
            if sample in seen:
                continue
            seen.add(sample)
            target.write(sample)
            count += 1
            if count >= args.max_examples:
                break
        print(f"Collected {count} human conversation messages")
        if count < args.max_examples:
            for repo in ["ParsBench/PersianSyntheticQA", "Heydaritoday/Persian-Synthetic-Instruct"]:
                print(f"Downloading supplementary dataset {repo}...")
                dataset = load_dataset(repo, split="train")
                for row in dataset:
                    instruction = next((str(row.get(k)).strip() for k in ["instruction", "question", "prompt", "query", "input"] if isinstance(row.get(k), str) and row.get(k).strip()), "")
                    answer = next((str(row.get(k)).strip() for k in ["output", "answer", "response", "completion", "chosen"] if isinstance(row.get(k), str) and row.get(k).strip()), "")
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
                if count >= args.max_examples:
                    break
    print(f"Wrote {count} examples to {output}")
    print("OASST1 is human-generated; supplementary Persian instruction corpora are synthetic. See DATASETS.md for provenance.")

if __name__ == "__main__":
    main()
