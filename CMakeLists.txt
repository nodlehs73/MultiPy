# Minimum required version of CMake
cmake_minimum_required(VERSION 3.12)

# Name of your project
project(mnumpy)

# Set the C++ standard to C++17
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- Find pybind11 ---
find_package(pybind11 REQUIRED)

# --- 1. CREATE THE TARGET ---
# We'll name our target 'mnumpy' to be consistent with the project.
# This is the name you will use in Python: `import mnumpy`
pybind11_add_module(mnumpy SHARED
    src/HazardPointerReclaimer.cpp
    src/HazardPointerOwner.cpp
    #src/ThreadSafeQueue.cpp
    src/ThreadPool.cpp
    src/bindings.cpp
)

# --- 2. MODIFY THE TARGET ---
# Now that the 'mnumpy' target exists, we can add properties to it,
# like telling it where to find header files.
target_include_directories(mnumpy PUBLIC include)
