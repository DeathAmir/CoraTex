# Training data

CoraTex's data preparation script uses public datasets from Hugging Face.

- **OpenAssistant/oasst1** — human-written and human-annotated multilingual conversations, Apache-2.0. The source contains English and a small Persian subset; the script defaults to English, Persian, and German.
- **ParsBench/PersianSyntheticQA** — Persian instruction/answer examples, Apache-2.0.
- **Heydaritoday/Persian-Synthetic-Instruct** — Persian instruction/answer examples, Apache-2.0.

The Persian supplementary corpora are synthetic, not human conversations. The script labels their provenance here and places them after OASST1. Review each upstream dataset card before redistribution or commercial use.

## Prepare

Python 3.10+ is recommended.

\`\`\`bash
python -m pip install -r requirements-training.txt
python scripts/fetch_datasets.py --output datasets/train.txt --max-examples 100000
\`\`\`

The downloader creates a local training corpus; it does not commit downloaded data to the repository.

## Train the current CPU neural baseline

\`\`\`bash
cargo run --release --bin train -- --input datasets/train.txt --output coratex.ctx --vocab 256 --width 32 --epochs 2 --max-tokens 50000
cargo run --release --bin chat -- coratex.ctx
\`\`\`

The Rust implementation includes a learned BPE tokenizer and a trainable neural next-token model (embedding + softmax output layer). This is a small experimental neural baseline, not a Transformer or a competitive general-purpose assistant. The CPU backend is the currently implemented training backend. Vulkan/wgpu and CUDA/ROCm acceleration are planned separately and are not advertised as available until they are implemented and tested on Windows and Linux.
