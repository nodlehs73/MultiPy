//
// Created by Chiper Andrei Alex on 7/19/25.
//

#ifndef RECLAIMERNODE_H
#define RECLAIMERNODE_H

#include <functional>

template<typename T>
void deleter (void *ptr) {
  delete static_cast<T*> (ptr);
}


struct ReclaimerNode {
  ReclaimerNode* next;
  void* data;
  std::function<void(void*)> deleter_ptr;

  template<typename T>
  ReclaimerNode (T* objectToDelete) :
    next(nullptr),
    data (objectToDelete),
    deleter_ptr(&deleter<T>) {}

  ~ReclaimerNode() {
    deleter_ptr (data);
  }
};

#endif //RECLAIMERNODE_H
