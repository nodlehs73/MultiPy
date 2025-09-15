#ifndef THREAD_SAFE_QUEUE_H
#define THREAD_SAFE_QUEUE_H

#include "NextNode.h"
#include <atomic>
#include "HazardPointerReclaimer.h"
#include "HazardPointerOwner.h"
#include <iostream>
#include <mutex>
#include <vector>
#include <queue>
#include <mutex>
#include <memory>

template<typename T>
class ThreadSafeQueue {
public:
  ThreadSafeQueue (const std::size_t slots) : queues_(slots), slots_(slots) {
    for (std::size_t i = 0; i < slots; ++i) {
      mutexes_.push_back (std::make_unique<std::mutex> ());
    }
  }

  bool pop (T& result, std::size_t slot) {
    std::lock_guard<std::mutex> lock (*mutexes_[slot]);

    if (!queues_[slot].empty()) {
      result = std::move (queues_[slot].front());
      queues_[slot].pop();
      
      return true;
    }

    return false;
  }

  bool popAny (T& result, std::size_t preferredSlot) {
    for (std::size_t offset = 0; offset < slots_; ++offset) {
      if (pop (result, (preferredSlot + offset) % slots_)) {
        return true;
      }
    }

    return false;
  }

  void push (T&& data) {
    std::size_t slot = rand() % slots_;
    
    std::lock_guard<std::mutex> lock (*mutexes_[slot]);
    queues_[slot].push (std::move (data));
  }

private:
  std::vector<std::queue<T>> queues_;
  std::vector<std::unique_ptr<std::mutex>> mutexes_;
  const std::size_t slots_;
};

#endif
