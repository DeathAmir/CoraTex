#include "coratex.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

static std::uint64_t hash_token(std::string_view value) {
    std::uint64_t hash = 14695981039346656037ull;
    for (unsigned char c : value) {
        hash ^= c;
        hash *= 1099511628211ull;
    }
    return hash;
}

static std::vector<std::uint64_t> tokenize(const std::string& text) {
    std::vector<std::uint64_t> tokens;
    std::string word;
    for (unsigned char c : text) {
        if (std::isspace(c) || std::ispunct(c)) {
            if (!word.empty()) {
                tokens.push_back(hash_token(word));
                word.clear();
            }
        } else {
            word.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    if (!word.empty()) tokens.push_back(hash_token(word));
    std::sort(tokens.begin(), tokens.end());
    tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
    return tokens;
}

static std::size_t load_dataset(CoraTexEngine* engine, const std::string& database) {
    const std::string dataset_path = "datasets/core.txt";
    const std::string marker_path = database + ".core-v1";
    if (std::filesystem::exists(marker_path)) return 0;
    std::ifstream input(dataset_path);
    if (!input) return 0;
    std::size_t loaded = 0;
    std::string entry;
    while (std::getline(input, entry)) {
        const auto separator = entry.find(" => ");
        if (separator == std::string::npos) continue;
        const std::string question = entry.substr(0, separator);
        const std::string answer = entry.substr(separator + 4);
        const auto tokens = tokenize(question);
        if (tokens.empty() || answer.empty()) continue;
        if (coratex_insert(engine, tokens.data(), tokens.size(),
            reinterpret_cast<const std::uint8_t*>(answer.data()), answer.size())) {
            ++loaded;
        }
    }
    if (loaded > 0) {
        std::ofstream marker(marker_path, std::ios::trunc);
        marker << "1 " << loaded << '\n';
    }
    return loaded;
}

int main(int argc, char** argv) {
    const std::string database = argc > 1 ? argv[1] : "coratex.db";
    CoraTexEngine* engine = coratex_create(
        reinterpret_cast<const std::uint8_t*>(database.data()),
        database.size()
    );
    if (!engine) {
        std::cerr << "Could not open CoraTex memory.\n";
        return 1;
    }

    const auto seeded = load_dataset(engine, database);
    std::cout << "CoraTex 0.2 | type /help for commands\n";
    if (seeded > 0) std::cout << "Loaded " << seeded << " training examples.\n";
    std::string line;
    std::vector<std::uint64_t> last_tokens;
    while (std::cout << "> " && std::getline(std::cin, line)) {
        if (line == "/exit") break;
        if (line == "/help") {
            std::cout << "/teach question => answer\n/yes\n/no\n/exit\n";
            continue;
        }
        if (line == "/yes" || line == "/no") {
            if (line == "/yes" && !last_tokens.empty()) {
                coratex_learn(engine, last_tokens.data(), last_tokens.size(), true);
                std::cout << "Feedback learned.\n";
            } else if (line == "/no" && !last_tokens.empty()) {
                coratex_learn(engine, last_tokens.data(), last_tokens.size(), false);
                std::cout << "Feedback learned.\n";
            } else {
                std::cout << "Ask a question first.\n";
            }
            continue;
        }
        if (line.rfind("/teach ", 0) == 0) {
            const std::string body = line.substr(7);
            const auto separator = body.find(" => ");
            if (separator == std::string::npos) {
                std::cout << "Use: /teach question => answer\n";
                continue;
            }
            const auto question = body.substr(0, separator);
            const auto answer = body.substr(separator + 4);
            auto tokens = tokenize(question);
            if (tokens.empty() || answer.empty() || !coratex_insert(engine, tokens.data(), tokens.size(),
                reinterpret_cast<const std::uint8_t*>(answer.data()), answer.size())) {
                std::cout << "Could not save this example.\n";
            } else {
                std::cout << "Learned.\n";
            }
            continue;
        }

        last_tokens = tokenize(line);
        std::vector<std::uint8_t> output(65536);
        const auto size = coratex_query(engine, last_tokens.data(), last_tokens.size(), 0.48f,
            output.data(), output.size());
        if (size > 0) {
            std::cout.write(reinterpret_cast<const char*>(output.data()), size);
            std::cout << '\n';
        } else {
            std::cout << "I do not know yet. Teach me with /teach question => answer\n";
        }
    }

    coratex_destroy(engine);
    return 0;
}
