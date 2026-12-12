use std::collections::HashMap;
use std::io::{Read, Write};

#[derive(Clone, Default)]
pub struct BpeTokenizer {
    pub vocab: Vec<String>,
    token_ids: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
}

impl BpeTokenizer {
    pub fn train(text: &str, target_vocab: usize) -> Self {
        let mut words: Vec<Vec<String>> = text.lines()
            .flat_map(|line| line.split_whitespace())
            .map(|word| word.chars().map(|c| c.to_string()).collect())
            .filter(|word: &Vec<String>| !word.is_empty())
            .collect();

        let mut vocab = vec!["<pad>".to_string(), "<unk>".to_string(), "<bos>".to_string(), "<eos>".to_string(), " ".to_string()];
        let mut seen: HashMap<String, u32> = vocab.iter().enumerate().map(|(i, s)| (s.clone(), i as u32)).collect();
        for word in &words {
            for token in word {
                if !seen.contains_key(token) {
                    seen.insert(token.clone(), vocab.len() as u32);
                    vocab.push(token.clone());
                }
            }
        }

        let mut merges = Vec::new();
        while vocab.len() < target_vocab {
            let mut counts: HashMap<(String, String), usize> = HashMap::new();
            for word in &words {
                for pair in word.windows(2) {
                    *counts.entry((pair[0].clone(), pair[1].clone())).or_default() += 1;
                }
            }
            let best = counts.into_iter()
                .filter(|(_, count)| *count >= 2)
                .max_by_key(|(_, count)| *count)
                .map(|(pair, _)| pair);
            let Some((left, right)) = best else { break };
            let merged = format!("{left}{right}");
            if seen.contains_key(&merged) { break; }
            seen.insert(merged.clone(), vocab.len() as u32);
            vocab.push(merged);
            merges.push((left.clone(), right.clone()));
            for word in &mut words {
                let mut next = Vec::with_capacity(word.len());
                let mut i = 0;
                while i < word.len() {
                    if i + 1 < word.len() && word[i] == left && word[i + 1] == right {
                        next.push(format!("{left}{right}"));
                        i += 2;
                    } else {
                        next.push(word[i].clone());
                        i += 1;
                    }
                }
                *word = next;
            }
        }
        let ranks = merges.into_iter().enumerate().map(|(rank, pair)| (pair, rank)).collect();
        let token_ids = vocab.iter().enumerate().map(|(i, token)| (token.clone(), i as u32)).collect();
        Self { vocab, token_ids, ranks }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut output = Vec::new();
        let words: Vec<&str> = text.split_whitespace().collect();
        for (word_index, word) in words.iter().enumerate() {
            let mut pieces: Vec<String> = word.chars().map(|c| c.to_string()).collect();
            loop {
                let mut best: Option<(usize, usize)> = None;
                for i in 0..pieces.len().saturating_sub(1) {
                    if let Some(rank) = self.ranks.get(&(pieces[i].clone(), pieces[i + 1].clone())) {
                        if best.map(|(_, current)| *rank < current).unwrap_or(true) {
                            best = Some((i, *rank));
                        }
                    }
                }
                let Some((index, _)) = best else { break };
                pieces[index] = format!("{}{}", pieces[index], pieces[index + 1]);
                pieces.remove(index + 1);
            }
            for piece in pieces {
                output.push(*self.token_ids.get(&piece).unwrap_or(&1));
            }
            if word_index + 1 < words.len() { output.push(4); }
        }
        output
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut output = String::new();
        for id in ids {
            if let Some(token) = self.vocab.get(*id as usize) {
                if token != "<pad>" && token != "<bos>" && token != "<eos>" && token != "<unk>" {
                    output.push_str(token);
                }
            }
        }
        output
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        let mut file = std::fs::File::create(path)?;
        file.write_all(b"CTXBPE01")?;
        file.write_all(&(self.vocab.len() as u32).to_le_bytes())?;
        for token in &self.vocab {
            file.write_all(&(token.len() as u32).to_le_bytes())?;
            file.write_all(token.as_bytes())?;
        }
        let mut merges: Vec<_> = self.ranks.iter().collect();
        merges.sort_by_key(|(_, rank)| **rank);
        file.write_all(&(merges.len() as u32).to_le_bytes())?;
        for ((left, right), _) in merges {
            for part in [left, right] {
                file.write_all(&(part.len() as u32).to_le_bytes())?;
                file.write_all(part.as_bytes())?;
            }
        }
        Ok(())
    }

    pub fn load(path: &str) -> std::io::Result<Self> {
        let mut file = std::fs::File::open(path)?;
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)?;
        if &magic != b"CTXBPE01" {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid tokenizer file"));
        }
        let read_u32 = |file: &mut std::fs::File| -> std::io::Result<u32> {
            let mut bytes = [0u8; 4];
            file.read_exact(&mut bytes)?;
            Ok(u32::from_le_bytes(bytes))
        };
        let vocab_count = read_u32(&mut file)? as usize;
        if vocab_count < 5 || vocab_count > 100_000 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "tokenizer vocabulary out of range"));
        }
        let mut vocab = Vec::with_capacity(vocab_count);
        for _ in 0..vocab_count {
            let len = read_u32(&mut file)? as usize;
            if len > 1_000_000 {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "token too large"));
            }
            let mut bytes = vec![0u8; len];
            file.read_exact(&mut bytes)?;
            vocab.push(String::from_utf8(bytes).map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?);
        }
        let merge_count = read_u32(&mut file)? as usize;
        if merge_count > 100_000 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "merge count out of range"));
        }
        let mut ranks = HashMap::new();
        for rank in 0..merge_count {
            let mut parts = Vec::new();
            for _ in 0..2 {
                let len = read_u32(&mut file)? as usize;
                if len > 1_000_000 {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "merge token too large"));
                }
                let mut bytes = vec![0u8; len];
                file.read_exact(&mut bytes)?;
                parts.push(String::from_utf8(bytes).map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?);
            }
            ranks.insert((parts.remove(0), parts.remove(0)), rank);
        }
        let token_ids = vocab.iter().enumerate().map(|(i, token)| (token.clone(), i as u32)).collect();
        Ok(Self { vocab, token_ids, ranks })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_round_trip_preserves_words() {
        let text = "hello world hello";
        let tokenizer = BpeTokenizer::train(text, 64);
        let ids = tokenizer.encode(text);
        assert_eq!(tokenizer.decode(&ids), text);
    }

    #[test]
    fn tokenizer_checkpoint_round_trip() {
        let path = std::env::temp_dir().join(format!("coratex-bpe-{}.bin", std::process::id()));
        let tokenizer = BpeTokenizer::train("سلام دنیا hello world", 64);
        tokenizer.save(path.to_str().unwrap()).unwrap();
        let loaded = BpeTokenizer::load(path.to_str().unwrap()).unwrap();
        assert_eq!(loaded.decode(&loaded.encode("سلام دنیا")), "سلام دنیا");
        let _ = std::fs::remove_file(path);
    }
}
