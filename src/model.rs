use crate::tokenizer::BpeTokenizer;
use std::io::{Read, Write};

pub struct NeuralBigram {
    vocab: usize,
    width: usize,
    embeddings: Vec<f32>,
    output: Vec<f32>,
    bias: Vec<f32>,
}

impl NeuralBigram {
    pub fn new(vocab: usize, width: usize, seed: u64) -> Self {
        let mut state = seed;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state as u32) as f32 / u32::MAX as f32 - 0.5) * 0.08
        };
        let mut embeddings = vec![0.0; vocab * width];
        let mut output = vec![0.0; vocab * width];
        for value in &mut embeddings { *value = random(); }
        for value in &mut output { *value = random(); }
        Self { vocab, width, embeddings, output, bias: vec![0.0; vocab] }
    }

    pub fn train(&mut self, tokens: &[u32], epochs: usize, learning_rate: f32) -> f64 {
        let mut loss_total = 0.0f64;
        let mut samples = 0usize;
        for epoch in 0..epochs {
            let rate = learning_rate / (1.0 + epoch as f32 * 0.15);
            for pair in tokens.windows(2) {
                let input = pair[0] as usize;
                let target = pair[1] as usize;
                if input >= self.vocab || target >= self.vocab { continue; }
                let start = input * self.width;
                let hidden = &self.embeddings[start..start + self.width];
                let mut logits = vec![0.0f32; self.vocab];
                let mut max_logit = f32::NEG_INFINITY;
                for token in 0..self.vocab {
                    let row = token * self.width;
                    let mut value = self.bias[token];
                    for j in 0..self.width {
                        value += hidden[j] * self.output[row + j];
                    }
                    logits[token] = value;
                    max_logit = max_logit.max(value);
                }
                let mut sum = 0.0f32;
                for value in &mut logits {
                    *value = (*value - max_logit).exp();
                    sum += *value;
                }
                if !sum.is_finite() || sum <= 0.0 { continue; }
                let probability = (logits[target] / sum).max(1e-9);
                loss_total -= (probability as f64).ln();
                samples += 1;

                let mut hidden_gradient = vec![0.0f32; self.width];
                for token in 0..self.vocab {
                    let mut gradient = logits[token] / sum;
                    if token == target { gradient -= 1.0; }
                    self.bias[token] -= rate * gradient;
                    let row = token * self.width;
                    for j in 0..self.width {
                        hidden_gradient[j] += gradient * self.output[row + j];
                        self.output[row + j] -= rate * gradient * hidden[j];
                    }
                }
                for j in 0..self.width {
                    self.embeddings[start + j] -= rate * hidden_gradient[j];
                }
            }
        }
        if samples == 0 { 0.0 } else { loss_total / samples as f64 }
    }

    pub fn generate(&self, tokenizer: &BpeTokenizer, prompt: &str, count: usize) -> String {
        let mut ids = tokenizer.encode(prompt);
        if ids.is_empty() { ids.push(2); }
        for _ in 0..count {
            let input = *ids.last().unwrap() as usize;
            if input >= self.vocab { break; }
            let start = input * self.width;
            let hidden = &self.embeddings[start..start + self.width];
            let mut best = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for token in 0..self.vocab {
                let row = token * self.width;
                let mut score = self.bias[token];
                for j in 0..self.width { score += hidden[j] * self.output[row + j]; }
                if score > best_score { best_score = score; best = token; }
            }
            ids.push(best as u32);
            if best == 3 { break; }
        }
        tokenizer.decode(&ids)
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut file = std::fs::File::create(path)?;
        file.write_all(b"CTXNN001")?;
        file.write_all(&(self.vocab as u32).to_le_bytes())?;
        file.write_all(&(self.width as u32).to_le_bytes())?;
        for values in [&self.embeddings, &self.output, &self.bias] {
            for value in values { file.write_all(&value.to_le_bytes())?; }
        }
        Ok(())
    }

    pub fn load(path: &str) -> std::io::Result<Self> {
        let mut file = std::fs::File::open(path)?;
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)?;
        if &magic != b"CTXNN001" { return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid CoraTex checkpoint")); }
        let mut value = [0u8; 4];
        file.read_exact(&mut value)?;
        let vocab = u32::from_le_bytes(value) as usize;
        file.read_exact(&mut value)?;
        let width = u32::from_le_bytes(value) as usize;
        if vocab == 0 || vocab > 100_000 || width == 0 || width > 4096 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "checkpoint dimensions out of range"));
        }
        let mut read_values = |count: usize| -> std::io::Result<Vec<f32>> {
            let mut result = Vec::with_capacity(count);
            for _ in 0..count {
                let mut bytes = [0u8; 4];
                file.read_exact(&mut bytes)?;
                result.push(f32::from_le_bytes(bytes));
            }
            Ok(result)
        };
        Ok(Self {
            vocab,
            width,
            embeddings: read_values(vocab * width)?,
            output: read_values(vocab * width)?,
            bias: read_values(vocab)?,
        })
    }
}
