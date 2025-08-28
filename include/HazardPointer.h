//
// Created by Chiper Andrei Alex on 7/19/25.
//

#ifndef HAZARDPOINTER_H
#define HAZARDPOINTER_H

#include <thread>
#include <atomic>

struct HazardPointer {
  std::atomic<std::thread::id> thread_id;
  std::atomic<void*> pointer;

  HazardPointer() : pointer (nullptr) {}
};
#endif //HAZARDPOINTER_H

