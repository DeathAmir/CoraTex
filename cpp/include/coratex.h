#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CoraTexEngine CoraTexEngine;

CoraTexEngine* coratex_create(const std::uint8_t* path, std::size_t path_len);
void coratex_destroy(CoraTexEngine* engine);
bool coratex_insert(CoraTexEngine* engine, const std::uint64_t* tokens, std::size_t token_count, const std::uint8_t* answer, std::size_t answer_len);
std::ptrdiff_t coratex_query(const CoraTexEngine* engine, const std::uint64_t* tokens, std::size_t token_count, float threshold, std::uint8_t* output, std::size_t output_capacity);
bool coratex_learn(CoraTexEngine* engine, const std::uint64_t* tokens, std::size_t token_count, bool positive);

#ifdef __cplusplus
}
#endif
