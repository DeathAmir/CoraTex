cmake_minimum_required(VERSION 3.20)
project(CoraTex LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_program(CARGO_EXECUTABLE cargo REQUIRED)

set(RUST_TARGET_DIR "${CMAKE_BINARY_DIR}/rust-target")
set(RUST_LIBRARY "${RUST_TARGET_DIR}/release/${CMAKE_STATIC_LIBRARY_PREFIX}coratex_memory${CMAKE_STATIC_LIBRARY_SUFFIX}")

add_custom_command(
    OUTPUT "${RUST_LIBRARY}"
    COMMAND "${CMAKE_COMMAND}" -E env "CARGO_TARGET_DIR=${RUST_TARGET_DIR}" "${CARGO_EXECUTABLE}" build --release --manifest-path "${CMAKE_SOURCE_DIR}/Cargo.toml"
    DEPENDS
        "${CMAKE_SOURCE_DIR}/Cargo.toml"
        "${CMAKE_SOURCE_DIR}/src/lib.rs"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    VERBATIM
)

add_custom_target(coratex_rust DEPENDS "${RUST_LIBRARY}")

add_library(coratex_memory STATIC IMPORTED GLOBAL)
set_target_properties(coratex_memory PROPERTIES
    IMPORTED_LOCATION "${RUST_LIBRARY}"
)
add_dependencies(coratex_memory coratex_rust)

add_executable(coratex cpp/src/main.cpp)
add_dependencies(coratex coratex_rust)
target_include_directories(coratex PRIVATE "${CMAKE_SOURCE_DIR}/cpp/include")
target_link_libraries(coratex PRIVATE coratex_memory)

if(WIN32)
    target_link_libraries(coratex PRIVATE ws2_32 advapi32 ntdll userenv)
endif()

if(UNIX AND NOT APPLE)
    target_link_libraries(coratex PRIVATE pthread dl m rt)
endif()
