cmake_minimum_required(VERSION 3.16)
project(rsno_gate1_eval LANGUAGES CXX)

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
    ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/openfhe-development/third-party/cereal/include
)
link_directories(${OpenFHE_LIBDIR})

add_executable(rsno_gate1_eval rsno_gate1_eval.cpp)
target_link_libraries(rsno_gate1_eval ${OpenFHE_LIBRARIES} OpenMP::OpenMP_CXX)
