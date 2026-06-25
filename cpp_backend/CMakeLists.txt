cmake_minimum_required(VERSION 3.16)

project(faceguard_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs objdetect dnn)
find_package(Threads REQUIRED)

add_executable(faceguard_cpp
    src/main.cpp
    src/model.cpp
    src/http_server.cpp
)

target_include_directories(faceguard_cpp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(faceguard_cpp PRIVATE
    ${OpenCV_LIBS}
    Threads::Threads
)

if (MSVC)
    target_compile_options(faceguard_cpp PRIVATE /W4)
else()
    target_compile_options(faceguard_cpp PRIVATE -Wall -Wextra -Wpedantic)
endif()
