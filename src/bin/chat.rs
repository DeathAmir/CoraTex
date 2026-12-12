use coratex_memory::model::NeuralBigram;
use coratex_memory::tokenizer::BpeTokenizer;
use std::io::{self, Write};

fn main() {
    let model_path = std::env::args().nth(1).unwrap_or_else(|| "coratex.ctx".to_string());
    let tokenizer = BpeTokenizer::load("coratex.tokenizer").unwrap_or_else(|error| {
        eprintln!("Cannot load tokenizer: {error}");
        std::process::exit(1);
    });
    let model = NeuralBigram::load(&model_path).unwrap_or_else(|error| {
        eprintln!("Cannot load model: {error}");
        std::process::exit(1);
    });
    println!("CoraTex neural text generator | /exit to quit");
    let stdin = io::stdin();
    loop {
        print!("You> ");
        let _ = io::stdout().flush();
        let mut prompt = String::new();
        if stdin.read_line(&mut prompt).is_err() || prompt.trim() == "/exit" { break; }
        let answer = model.generate(&tokenizer, &prompt, 96);
        println!("CoraTex> {answer}");
    }
}
