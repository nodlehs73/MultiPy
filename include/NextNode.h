//
// Created by Chiper Andrei Alex on 7/17/25.
//

#ifndef NEXT_NODE_H
#define NEXT_NODE_H

#include <atomic>

template<typename T>
struct NextNode {
  std::atomic<NextNode*> next;
  T data;
  
  NextNode () : next (nullptr) {}
  explicit NextNode(T data) : next(nullptr), data (std::move (data)) {}
//  explicit NextNode(T&& data) : data_ (std::move (data)) {}
};
#endif //NEXT_NODE_H

