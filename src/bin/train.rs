use coratex_memory::model::NeuralBigram;
use coratex_memory::tokenizer::BpeTokenizer;
use std::env;
use std::fs;

fn option(args: &[String], name: &str, fallback: &str) -> String {
    args.iter().position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
        .unwrap_or_else(|| fallback.to_string())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let input = option(&args, "--input", "datasets/train.txt");
    let output = option(&args, "--output", "coratex.ctx");
    let vocab_size = option(&args, "--vocab", "256").parse::<usize>().unwrap_or(256).clamp(64, 2048);
    let width = option(&args, "--width", "32").parse::<usize>().unwrap_or(32).clamp(16, 256);
    let epochs = option(&args, "--epochs", "2").parse::<usize>().unwrap_or(2).clamp(1, 100);
    let max_tokens = option(&args, "--max-tokens", "50000").parse::<usize>().unwrap_or(50000).clamp(1000, 2_000_000);
    let text = fs::read_to_string(&input).unwrap_or_else(|error| {
        eprintln!("Cannot read {input}: {error}");
        std::process::exit(1);
    });
    if text.trim().is_empty() {
        eprintln!("Training corpus is empty.");
        std::process::exit(1);
    }
    println!("CoraTex Neural Trainer | backend=CPU");
    println!("Corpus: {} bytes", text.len());
    println!("Training Rust BPE tokenizer...");
    let tokenizer = BpeTokenizer::train(&text, vocab_size);
    let mut tokens = tokenizer.encode(&text);
    tokens.truncate(max_tokens);
    if tokens.len() < 3 {
        eprintln!("Not enough tokens to train.");
        std::process::exit(1);
    }
    println!("Vocabulary: {} | training tokens: {}", tokenizer.vocab.len(), tokens.len());
    println!("Training neural next-token model...");
    let mut model = NeuralBigram::new(tokenizer.vocab.len(), width, 0xC0A7E5);
    for epoch in 0..epochs {
        let loss = model.train(&tokens, 1, 0.025);
        println!("epoch {}/{} | cross_entropy={:.5}", epoch + 1, epochs, loss);
    }
    if let Err(error) = tokenizer.save("coratex.tokenizer") {
        eprintln!("Tokenizer save failed: {error}");
        std::process::exit(1);
    }
    if let Err(error) = model.save(&output) {
        eprintln!("Model save failed: {error}");
        std::process::exit(1);
    }
    println!("Saved model: {output}");
    println!("Saved tokenizer: coratex.tokenizer");
}
