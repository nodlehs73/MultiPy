cmake_minimum_required(VERSION 3.12)


project(mnumpy)


set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


find_package(pybind11 REQUIRED)


pybind11_add_module(mnumpy SHARED
    src/HazardPointerReclaimer.cpp
    src/HazardPointerOwner.cpp
    src/ThreadPool.cpp
    src/bindings.cpp
)

target_include_directories(mnumpy PUBLIC include)
