pub mod tokenizer;
pub mod model;

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::ptr;
use std::slice;

const MAGIC: &[u8; 8] = b"CORATEX1";
const MIN_WEIGHT: f32 = 0.25;
const MAX_WEIGHT: f32 = 4.0;
const LEARNING_RATE: f32 = 0.08;

#[derive(Clone)]
struct Record {
    tokens: Vec<u64>,
    answer: String,
}

pub struct Engine {
    path: String,
    records: Vec<Record>,
    index: HashMap<u64, Vec<usize>>,
    weights: HashMap<u64, f32>,
}

impl Engine {
    fn new(path: String) -> Self {
        let mut engine = Self {
            path,
            records: Vec::new(),
            index: HashMap::new(),
            weights: HashMap::new(),
        };
        engine.load();
        engine
    }

    fn rebuild_index(&mut self) {
        self.index.clear();
        for (record_id, record) in self.records.iter().enumerate() {
            for token in &record.tokens {
                self.index.entry(*token).or_default().push(record_id);
            }
        }
    }

    fn load(&mut self) {
        let path = Path::new(&self.path);
        if !path.exists() {
            return;
        }
        let mut bytes = Vec::new();
        if File::open(path).and_then(|mut f| f.read_to_end(&mut bytes)).is_err() {
            return;
        }
        let mut reader = Cursor::new(&bytes);
        if reader.take(8) != Some(MAGIC.as_slice()) {
            return;
        }
        let Some(record_count) = reader.u32() else { return };
        if record_count > 2_000_000 {
            return;
        }
        for _ in 0..record_count {
            let Some(token_count) = reader.u32() else { return };
            if token_count > 1_000_000 { return; }
            let mut tokens = Vec::with_capacity(token_count as usize);
            for _ in 0..token_count {
                let Some(token) = reader.u64() else { return };
                tokens.push(token);
            }
            let Some(answer_len) = reader.u32() else { return };
            let Some(answer_bytes) = reader.bytes(answer_len as usize) else { return };
            let answer = String::from_utf8_lossy(answer_bytes).into_owned();
            self.records.push(Record { tokens, answer });
        }
        let Some(weight_count) = reader.u32() else { return };
        if weight_count > 4_000_000 { return; }
        for _ in 0..weight_count {
            let (Some(token), Some(weight)) = (reader.u64(), reader.f32()) else { return };
            if weight.is_finite() {
                self.weights.insert(token, weight.clamp(MIN_WEIGHT, MAX_WEIGHT));
            }
        }
        self.rebuild_index();
    }

    fn save(&self) -> bool {
        let temporary = format!("{}.tmp", self.path);
        let result = (|| -> std::io::Result<()> {
            if let Some(parent) = Path::new(&self.path).parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let mut file = File::create(&temporary)?;
            file.write_all(MAGIC)?;
            write_u32(&mut file, self.records.len() as u32)?;
            for record in &self.records {
                write_u32(&mut file, record.tokens.len() as u32)?;
                for token in &record.tokens {
                    file.write_all(&token.to_le_bytes())?;
                }
                write_u32(&mut file, record.answer.len() as u32)?;
                file.write_all(record.answer.as_bytes())?;
            }
            write_u32(&mut file, self.weights.len() as u32)?;
            for (token, weight) in &self.weights {
                file.write_all(&token.to_le_bytes())?;
                file.write_all(&weight.to_le_bytes())?;
            }
            file.sync_all()?;
            fs::rename(&temporary, &self.path)?;
            Ok(())
        })();
        result.is_ok()
    }

    fn insert(&mut self, tokens: &[u64], answer: &str) -> bool {
        if tokens.is_empty() || answer.is_empty() || tokens.len() > 1_000_000 {
            return false;
        }
        let mut unique = tokens.to_vec();
        unique.sort_unstable();
        unique.dedup();
        let id = self.records.len();
        self.records.push(Record { tokens: unique.clone(), answer: answer.to_owned() });
        for token in unique {
            self.index.entry(token).or_default().push(id);
            self.weights.entry(token).or_insert(1.0);
        }
        self.save()
    }

    fn query(&self, tokens: &[u64], threshold: f32) -> Option<&str> {
        if tokens.is_empty() {
            return None;
        }
        let mut query = tokens.to_vec();
        query.sort_unstable();
        query.dedup();
        let mut candidates: HashMap<usize, u32> = HashMap::new();
        for token in &query {
            if let Some(ids) = self.index.get(token) {
                for id in ids {
                    *candidates.entry(*id).or_insert(0) += 1;
                }
            }
        }
        let query_mass: f32 = query.iter().map(|t| self.weight(*t)).sum();
        let mut best_id = None;
        let mut best_score = 0.0f32;
        for (id, _) in candidates {
            let record = &self.records[id];
            let common: f32 = record.tokens.iter()
                .filter(|t| query.binary_search(t).is_ok())
                .map(|t| self.weight(*t))
                .sum();
            let record_mass: f32 = record.tokens.iter().map(|t| self.weight(*t)).sum();
            let score = (2.0 * common) / (query_mass + record_mass + f32::EPSILON);
            if score > best_score {
                best_score = score;
                best_id = Some(id);
            }
        }
        if best_score >= threshold {
            best_id.map(|id| self.records[id].answer.as_str())
        } else {
            None
        }
    }

    fn learn(&mut self, tokens: &[u64], positive: bool) -> bool {
        let direction = if positive { 1.0 } else { -1.0 };
        let unique: HashSet<u64> = tokens.iter().copied().collect();
        for token in unique {
            let weight = self.weights.entry(token).or_insert(1.0);
            *weight = (*weight + direction * LEARNING_RATE).clamp(MIN_WEIGHT, MAX_WEIGHT);
        }
        self.save()
    }

    fn weight(&self, token: u64) -> f32 {
        self.weights.get(&token).copied().unwrap_or(1.0)
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self { Self { data, offset: 0 } }
    fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.offset.checked_add(len)?;
        let value = self.data.get(self.offset..end)?;
        self.offset = end;
        Some(value)
    }
    fn take(&mut self, len: usize) -> Option<&'a [u8]> { self.bytes(len) }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.bytes(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.bytes(8)?.try_into().ok()?))
    }
    fn f32(&mut self) -> Option<f32> {
        Some(f32::from_le_bytes(self.bytes(4)?.try_into().ok()?))
    }
}

fn write_u32(file: &mut File, value: u32) -> std::io::Result<()> {
    file.write_all(&value.to_le_bytes())
}

#[no_mangle]
pub extern "C" fn coratex_create(path: *const u8, path_len: usize) -> *mut Engine {
    if path.is_null() || path_len == 0 || path_len > 32768 { return ptr::null_mut(); }
    let bytes = unsafe { slice::from_raw_parts(path, path_len) };
    let path = String::from_utf8_lossy(bytes).into_owned();
    Box::into_raw(Box::new(Engine::new(path)))
}

#[no_mangle]
pub extern "C" fn coratex_destroy(engine: *mut Engine) {
    if !engine.is_null() {
        unsafe { drop(Box::from_raw(engine)); }
    }
}

#[no_mangle]
pub extern "C" fn coratex_insert(
    engine: *mut Engine,
    tokens: *const u64,
    token_count: usize,
    answer: *const u8,
    answer_len: usize,
) -> bool {
    if engine.is_null() || tokens.is_null() || answer.is_null() || token_count == 0 || token_count > 1_000_000 || answer_len == 0 || answer_len > 16_777_216 {
        return false;
    }
    let token_slice = unsafe { slice::from_raw_parts(tokens, token_count) };
    let answer_bytes = unsafe { slice::from_raw_parts(answer, answer_len) };
    let answer_text = String::from_utf8_lossy(answer_bytes);
    unsafe { (&mut *engine).insert(token_slice, &answer_text) }
}

#[no_mangle]
pub extern "C" fn coratex_query(
    engine: *const Engine,
    tokens: *const u64,
    token_count: usize,
    threshold: f32,
    output: *mut u8,
    output_capacity: usize,
) -> isize {
    if engine.is_null() || tokens.is_null() || output.is_null() || token_count == 0 || token_count > 1_000_000 || output_capacity == 0 || !threshold.is_finite() {
        return -1;
    }
    let token_slice = unsafe { slice::from_raw_parts(tokens, token_count) };
    let result = unsafe { (&*engine).query(token_slice, threshold.clamp(0.0, 1.0)) };
    let Some(answer) = result else { return 0 };
    if answer.len() > output_capacity { return -2; }
    unsafe { ptr::copy_nonoverlapping(answer.as_ptr(), output, answer.len()); }
    answer.len() as isize
}

#[no_mangle]
pub extern "C" fn coratex_learn(
    engine: *mut Engine,
    tokens: *const u64,
    token_count: usize,
    positive: bool,
) -> bool {
    if engine.is_null() || tokens.is_null() || token_count == 0 || token_count > 1_000_000 {
        return false;
    }
    let token_slice = unsafe { slice::from_raw_parts(tokens, token_count) };
    unsafe { (&mut *engine).learn(token_slice, positive) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_finds_exact_record() {
        let path = std::env::temp_dir().join(format!("coratex-test-{}.bin", std::process::id()));
        let mut engine = Engine::new(path.to_string_lossy().into_owned());
        assert!(engine.insert(&[11, 22, 33], "answer"));
        assert_eq!(engine.query(&[11, 22, 33], 0.8), Some("answer"));
        let _ = fs::remove_file(path);
    }

    #[test]
    fn unrelated_query_is_rejected() {
        let path = std::env::temp_dir().join(format!("coratex-test-empty-{}.bin", std::process::id()));
        let mut engine = Engine::new(path.to_string_lossy().into_owned());
        assert!(engine.insert(&[11, 22], "answer"));
        assert_eq!(engine.query(&[90, 91], 0.5), None);
        let _ = fs::remove_file(path);
    }
}
