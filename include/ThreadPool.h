//
// Created by Chiper Andrei Alex on 7/27/25.
//

#ifndef THREADPOOL_H
#define THREADPOOL_H

#include <future>
#include <thread>
#include <vector>
#include "ThreadSafeQueue.h"
#include "FunctionWrapper.h"

class ThreadPool {
public:


  explicit ThreadPool(std::size_t numberOfThreads);
  ~ThreadPool();
  
  template<typename FunctionType>
  auto submit(FunctionType&& taskToPack) -> std::future<decltype(taskToPack())> {
    using result_type = decltype(taskToPack());
    std::packaged_task<result_type()> task(std::forward<FunctionType>(taskToPack));
    std::future<result_type> res = task.get_future();
    taskQueue.push(FunctionWrapper(std::move(task)));
    return res;
  }

private:

  std::vector<std::thread> workerThreads;
  std::atomic<bool> done;
  ThreadSafeQueue<FunctionWrapper> taskQueue;

  void threadWork (std::size_t slot);

};
#endif //THREADPOOL_H

