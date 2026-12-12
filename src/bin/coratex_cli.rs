use std::io::{self, Write};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

const RESET: &str = "\x1b[0m";
const CYAN: &str = "\x1b[96m";
const GOLD: &str = "\x1b[93m";
const GREEN: &str = "\x1b[92m";
const RED: &str = "\x1b[91m";
const DIM: &str = "\x1b[90m";

#[derive(Clone)]
struct Settings { device: String, model: String, dataset: String, epochs: String, vocab: String, width: String }

impl Default for Settings {
    fn default() -> Self {
        Self { device: "auto".into(), model: "coratex.ctx".into(), dataset: "datasets/train.txt".into(), epochs: "2".into(), vocab: "256".into(), width: "32".into() }
    }
}

impl Settings {
    fn load() -> Self {
        let mut s = Self::default();
        if let Ok(data) = std::fs::read_to_string("coratex.toml") {
            for line in data.lines() {
                let mut p = line.splitn(2, '=');
                let key = p.next().unwrap_or("").trim();
                let val = p.next().unwrap_or("").trim().trim_matches('"').to_string();
                match key {
                    "device" => s.device = val,
                    "model" => s.model = val,
                    "dataset" => s.dataset = val,
                    "epochs" => s.epochs = val,
                    "vocab" => s.vocab = val,
                    "width" => s.width = val,
                    _ => {}
                }
            }
        }
        s
    }
    fn save(&self) {
        let data = format!("device = \"{}\"\nmodel = \"{}\"\ndataset = \"{}\"\nepochs = \"{}\"\nvocab = \"{}\"\nwidth = \"{}\"\n", self.device, self.model, self.dataset, self.epochs, self.vocab, self.width);
        if let Err(e) = std::fs::write("coratex.toml", data) { println!("{RED}Could not save config: {e}{RESET}"); }
        else { println!("{GREEN}Settings saved to coratex.toml{RESET}"); }
    }
}

fn run_capture(program: &str, args: &[&str]) -> Option<String> {
    Command::new(program).args(args).stdout(Stdio::piped()).stderr(Stdio::null()).output().ok()
        .filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn hardware() -> Vec<(String, String)> {
    let mut found = Vec::new();
    if let Some(v) = run_capture("nvidia-smi", &["--query-gpu=name", "--format=csv,noheader"]) {
        for name in v.lines() { found.push(("NVIDIA".into(), name.trim().into())); }
    }
    if let Some(v) = run_capture("rocminfo", &[]) {
        let name = v.lines().find(|l| l.contains("Marketing Name:")).map(|l| l.trim().replace("Marketing Name:", "").trim().to_string()).unwrap_or_else(|| "AMD ROCm device".into());
        found.push(("AMD ROCm".into(), name));
    }
    if let Some(v) = run_capture("vulkaninfo", &["--summary"]) {
        for line in v.lines().filter(|l| l.trim_start().starts_with("deviceName")) {
            found.push(("Vulkan".into(), line.split('=').nth(1).unwrap_or(line).trim().into()));
        }
    }
    found
}

fn spinner(label: &str) {
    let frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
    for i in 0..20 {
        print!("\r{CYAN}{}{RESET} {label}", frames[i % frames.len()]);
        let _ = io::stdout().flush();
        thread::sleep(Duration::from_millis(35));
    }
    println!("\r{GREEN}✓{RESET} {label}");
}

fn banner() {
    println!("{CYAN}   ____                 _____          __{RESET}");
    println!("{CYAN}  / ___|   ___   _ __  |_   _|__  __  / /{RESET}");
    println!("{GOLD} | |      / _ \\ | '__|   | | / _ \\ \\/ / {RESET}");
    println!("{GOLD} | |___  | (_) || |      | ||  __/  >  <  {RESET}");
    println!("{CYAN}  \\____|  \\___/ |_|      |_| \\___| /_/\\_\\{RESET}");
    println!("{DIM}  Neural Console  •  Rust engine  •  interactive control{RESET}\n");
}

fn prompt(label: &str, current: &str) -> String {
    print!("{GOLD}{label}{RESET} [{current}]: ");
    let _ = io::stdout().flush();
    let mut value = String::new();
    if io::stdin().read_line(&mut value).is_ok() && !value.trim().is_empty() { value.trim().to_string() } else { current.to_string() }
}

fn train(s: &Settings) {
    let device = s.device.to_lowercase();
    if device != "auto" && device != "cpu" {
        println!("{GOLD}Requested {device}, but this build's neural trainer currently has CPU execution only.{RESET}");
        println!("{DIM}GPU discovery is informational; CUDA/ROCm/Vulkan model kernels are not wired into this model yet.{RESET}");
        return;
    }
    if device == "auto" {
        spinner("Checking available compute devices");
        let gpus = hardware();
        if gpus.is_empty() { println!("{GREEN}Auto selected CPU: no usable GPU runtime was detected.{RESET}"); }
        else {
            for (kind, name) in gpus { println!("  {CYAN}{kind}{RESET}: {name} {DIM}(detected; backend not enabled in this model build){RESET}"); }
            println!("{GREEN}Auto selected CPU fallback.{RESET}");
        }
    }
    let exe = std::env::current_exe().unwrap_or_default();
    let trainer = exe.parent().unwrap_or(std::path::Path::new(".")).join(if cfg!(windows) { "train.exe" } else { "train" });
    println!("{CYAN}Starting training...{RESET}");
    let status = Command::new(trainer).args(["--input", &s.dataset, "--output", &s.model, "--epochs", &s.epochs, "--vocab", &s.vocab, "--width", &s.width]).status();
    if !matches!(status, Ok(x) if x.success()) { println!("{RED}Training failed. Check dataset path and trainer output.{RESET}"); }
}

fn chat(s: &Settings) {
    let exe = std::env::current_exe().unwrap_or_default();
    let program = exe.parent().unwrap_or(std::path::Path::new(".")).join(if cfg!(windows) { "chat.exe" } else { "chat" });
    let _ = Command::new(program).arg(&s.model).status();
}

fn main() {
    let _ = std::env::var("TERM").unwrap_or_default();
    let mut settings = Settings::load();
    banner();
    spinner("Initializing CoraTex console");
    println!("{DIM}Config: coratex.toml  |  type help for commands{RESET}");
    loop {
        print!("\n{CYAN}CoraTex{GOLD}>{RESET} ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        if io::stdin().read_line(&mut line).is_err() { break; }
        let mut parts = line.split_whitespace();
        match parts.next().unwrap_or("").to_lowercase().as_str() {
            "help" | "?" => println!("  {GOLD}status{RESET}     system and device overview\n  {GOLD}device{RESET}     auto | cpu | cuda | rocm | vulkan\n  {GOLD}settings{RESET}   edit model and training settings\n  {GOLD}save{RESET}       save coratex.toml\n  {GOLD}train{RESET}      train configured model\n  {GOLD}chat{RESET}       open interactive model chat\n  {GOLD}exit{RESET}       close console"),
            "status" => {
                println!("Model: {} | Dataset: {} | Device policy: {}", settings.model, settings.dataset, settings.device);
                let gpus = hardware();
                if gpus.is_empty() { println!("GPU discovery: no NVIDIA/ROCm/Vulkan utility reported a device."); }
                else { for (kind, name) in gpus { println!("  {kind}: {name}"); } }
                println!("{DIM}Execution note: current neural baseline runs on CPU.{RESET}");
            }
            "device" => {
                let value = parts.next().unwrap_or("auto").to_lowercase();
                if ["auto","cpu","cuda","rocm","vulkan"].contains(&value.as_str()) { settings.device = value; println!("Device policy set to {}", settings.device); }
                else { println!("{RED}Use auto, cpu, cuda, rocm, or vulkan.{RESET}"); }
            }
            "settings" => {
                settings.model = prompt("Model checkpoint", &settings.model);
                settings.dataset = prompt("Training dataset", &settings.dataset);
                settings.epochs = prompt("Epochs", &settings.epochs);
                settings.vocab = prompt("Vocabulary size", &settings.vocab);
                settings.width = prompt("Embedding width", &settings.width);
            }
            "save" => settings.save(),
            "train" => train(&settings),
            "chat" => chat(&settings),
            "exit" | "quit" => break,
            "" => {}
            other => println!("{RED}Unknown command: {other}. Type help.{RESET}"),
        }
    }
    println!("{CYAN}CoraTex offline. See you, engineer.{RESET}");
}
