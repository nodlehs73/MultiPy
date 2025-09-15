cmake_minimum_required(VERSION 3.12)


project(mnumpy)


set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

<<<<<<< HEAD

=======
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -mtune=native -ffast-math -DNDEBUG")
# --- Find pybind11 ---
>>>>>>> 182bb36 (Added bench and conditional var)
find_package(pybind11 REQUIRED)


pybind11_add_module(mnumpy SHARED
    src/HazardPointerReclaimer.cpp
    src/HazardPointerOwner.cpp
    src/ThreadPool.cpp
    src/bindings.cpp
)

target_include_directories(mnumpy PUBLIC include)
