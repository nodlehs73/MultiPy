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
  {
    std::lock_guard<std::mutex> lock (wakeMutex);
    done.store (true);
  }
  wakeCondition.notify_all ();

  for (auto &thread : workerThreads) {
    thread.join();
  }
}

void ThreadPool::threadWork (std::size_t slot) {
  while (done.load() == false) {
    FunctionWrapper task;
    bool gotTask = taskQueue.popAny (task, slot);

    if (!gotTask) {
      std::unique_lock<std::mutex> lock (wakeMutex);
      wakeCondition.wait (lock, [&] {
        return done.load() || (gotTask = taskQueue.popAny (task, slot));
      });
    }

    if (gotTask) {
      task();
    }
  }
}

void ThreadPool::wakeWorker () {

  { std::lock_guard<std::mutex> lock (wakeMutex); }

  wakeCondition.notify_one ();
}
