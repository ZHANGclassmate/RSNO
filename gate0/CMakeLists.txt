cmake_minimum_required(VERSION 3.16)
project(rsno_gate0_bench LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native")

find_package(OpenMP REQUIRED)
find_package(OpenFHE CONFIG REQUIRED)

include_directories(
    ${OPENMP_INCLUDES}
    ${OpenFHE_INCLUDE}
    ${OpenFHE_INCLUDE}/core
    ${OpenFHE_INCLUDE}/pke
    ${OpenFHE_INCLUDE}/binfhe
)
link_directories(${OpenFHE_LIBDIR})

add_executable(rsno_gate0_bench rsno_gate0_bench.cpp)
target_link_libraries(rsno_gate0_bench ${OpenFHE_LIBRARIES} OpenMP::OpenMP_CXX)

add_executable(rsno_gate0_probe rsno_gate0_probe.cpp)
target_link_libraries(rsno_gate0_probe ${OpenFHE_LIBRARIES} OpenMP::OpenMP_CXX)
