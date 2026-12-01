cmake_minimum_required(VERSION 3.16)
project(HandwrittenDigitRecognition VERSION 1.0.0 LANGUAGES CXX)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(HDR_ENABLE_SANITIZERS "Enable address and undefined-behavior sanitizers" OFF)

function(hdr_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
    endif()
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
endfunction()

add_library(digit_core
    src/Activation.cpp
    src/Dataset.cpp
    src/ImageProcessor.cpp
    src/NeuralNetwork.cpp
    src/ModelManager.cpp
    src/Evaluation.cpp
    src/Trainer.cpp
)
target_include_directories(digit_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(digit_core PUBLIC cxx_std_17)
hdr_warnings(digit_core)

if(HDR_ENABLE_SANITIZERS)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
        target_compile_options(digit_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(digit_core PUBLIC -fsanitize=address,undefined)
    else()
        message(FATAL_ERROR "HDR_ENABLE_SANITIZERS requires GCC or Clang on a supported platform")
    endif()
endif()

add_executable(digit_recognizer src/main.cpp)
target_link_libraries(digit_recognizer PRIVATE digit_core)
hdr_warnings(digit_recognizer)

include(CTest)
if(BUILD_TESTING)
    foreach(name dataset network prediction model training)
        add_executable(test_${name} tests/test_${name}.cpp)
        target_link_libraries(test_${name} PRIVATE digit_core)
        hdr_warnings(test_${name})
        add_test(NAME ${name} COMMAND test_${name})
        set_tests_properties(${name} PROPERTIES TIMEOUT 120)
    endforeach()

    add_executable(make_fixtures tests/make_fixtures.cpp)
    target_link_libraries(make_fixtures PRIVATE digit_core)
    hdr_warnings(make_fixtures)
    add_test(NAME cli COMMAND ${CMAKE_COMMAND}
        -DAPP=$<TARGET_FILE:digit_recognizer>
        -DFIXTURES=$<TARGET_FILE:make_fixtures>
        -DWORK=${CMAKE_CURRENT_BINARY_DIR}/cli-smoke
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_smoke.cmake)
    set_tests_properties(cli PROPERTIES TIMEOUT 120)
endif()

install(TARGETS digit_recognizer RUNTIME DESTINATION bin)
