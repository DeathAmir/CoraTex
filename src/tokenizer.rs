use std::collections::HashMap;

#[derive(Clone, Default)]
pub struct BpeTokenizer {
    pub vocab: Vec<String>,
    ranks: HashMap<(String, String), usize>,
}

impl BpeTokenizer {
    pub fn train(text: &str, target_vocab: usize) -> Self {
        let mut words: Vec<Vec<String>> = text.lines()
            .flat_map(|line| line.split_whitespace())
            .map(|word| word.chars().map(|c| c.to_string()).collect())
            .filter(|word: &Vec<String>| !word.is_empty())
            .collect();

        let mut vocab = vec!["<pad>".to_string(), "<unk>".to_string(), "<bos>".to_string(), "<eos>".to_string()];
        let mut seen = HashMap::new();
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
        Self { vocab, ranks }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut output = Vec::new();
        for word in text.split_whitespace() {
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
                let id = self.vocab.iter().position(|token| token == &piece).unwrap_or(1) as u32;
                output.push(id);
            }
            let space = self.vocab.iter().position(|token| token == " ") ;
            if let Some(id) = space { output.push(id as u32); }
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
        use std::io::Write;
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_round_trip_preserves_words() {
        let text = "hello world hello";
        let tokenizer = BpeTokenizer::train(text, 64);
        let ids = tokenizer.encode(text);
        assert_eq!(tokenizer.decode(&ids), "hello world hello ");
    }
}
