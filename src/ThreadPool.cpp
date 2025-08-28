//
// Created by Chiper Andrei Alex on 7/27/25.
//

#include "../include/ThreadPool.h"
#include <functional>


ThreadPool::ThreadPool(const std::size_t numberOfThreads) : done (false), taskQueue (numberOfThreads){
  
  for (int i = 0; i < numberOfThreads; ++i) {
    workerThreads.emplace_back (std::bind (&ThreadPool::threadWork, this, i));
  }
}

ThreadPool::~ThreadPool () {
  done.store (true);

  for (auto &thread : workerThreads) {
    thread.join();
  }
}

void ThreadPool::threadWork (std::size_t slot) {
  while (done.load() == false) {
    FunctionWrapper task;
    if (taskQueue.pop(task, slot)) {
      task();
    } else {
      std::this_thread::yield();
    }
  }
}

