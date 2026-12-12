# CoraTex

CoraTex is an experimental Rust-first language-model project with a C++ console frontend and a persistent retrieval-memory component.

## Current neural experiment

- Rust BPE tokenizer with a serializable vocabulary and merge table.
- Trainable neural next-token baseline (token embeddings + softmax projection).
- Checkpoint save/load and a small text-generation CLI.
- CPU training on Windows and Linux.
- Existing C ABI memory engine remains available to the C++ application.

This is an educational neural baseline, not a Transformer or a production conversational model. Vulkan/wgpu, NVIDIA CUDA, and AMD ROCm acceleration are not yet implemented.

## Prepare a dataset

Python 3.10+:

    python -m pip install -r requirements-training.txt
    python scripts/fetch_datasets.py --output datasets/train.txt --max-examples 100000

The downloader starts with OpenAssistant OASST1, a human-written multilingual conversation dataset under Apache-2.0, then adds optional Persian instruction datasets. Read DATASETS.md for provenance and license notes.

## Train and chat

    cargo test --release
    cargo run --release --bin train -- --input datasets/train.txt --output coratex.ctx --vocab 256 --width 32 --epochs 2 --max-tokens 50000
    cargo run --release --bin chat -- coratex.ctx

The model and tokenizer are written to coratex.ctx and coratex.tokenizer.

## Build the C++ frontend

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --config Release --parallel

CI builds and tests on Windows and Linux.


## CoraTex terminal console

Build the interactive terminal controller and its helper programs:

```bash
cargo build --release --bins
```

The main executable is `target/release/CoraTexCli.exe` on Windows and `target/release/CoraTexCli` on Linux. Keep the adjacent `train` and `chat` executables beside it. Start the console with:

```bash
./target/release/CoraTexCli
```

On first run, copy `coratex.toml.example` to `coratex.toml`. Inside the console, use `help`, `status`, `device auto`, `settings`, `save`, `train`, and `chat`. The console animates its startup indicator and reports detected NVIDIA, AMD ROCm, and Vulkan devices.

Device status is deliberately explicit: this neural baseline currently executes on CPU. GPU utilities are detected for diagnostics, but CUDA/ROCm/Vulkan model execution is not yet connected. Selecting a GPU-only mode therefore does not silently pretend to accelerate training.

On Debian/Ubuntu, install the packaging prerequisite `dpkg-deb`, then run:

```bash
bash packaging/build-deb.sh
```

The package is written to `dist/coratex-cli_0.1.0_amd64.deb`. CI also uploads Windows, Linux, and Debian artifacts when builds pass.
