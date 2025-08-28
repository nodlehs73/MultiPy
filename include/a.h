//
// Created by Chiper Andrei Alex on 7/17/25.
//

#ifndef THREAD_SAFE_QUEUE_H
#define THREAD_SAFE_QUEUE_H

#include "NextNode.h"
#include <atomic>
#include "HazardPointerReclaimer.h"
#include "HazardPointerOwner.h"

template<typename T>
class ThreadSafeQueue {
public:
  bool try_pop (T &result) {
    std::atomic<void*>& hazardPointer= HazardPointerOwner::getHazardPointerOwner();

    while (true) {
    NextNode<T>* currentNode = head.load()->next.load();
    hazardPointer.store (currentNode);

    if (currentNode == nullptr) {
      return false;
    }

    if (head.load()->next.load() != currentNode) {
      continue;
    }

    if (head.load()->next.compare_exchange_strong(currentNode, currentNode->next)) {
      hazardPointer.store (nullptr);
      result = std::move (currentNode->data);

      if (HazardPointerReclaimer::isHazardous(currentNode)) {
        HazardPointerReclaimer::reclaim_later(currentNode);
      } else {
        delete currentNode;
      }

      HazardPointerReclaimer::reclaimNodesWithNoHazards(); // poate schimbam

      return true;
    }
  
  }
}

  void push (T data) {
      NextNode<T>* currentNode = new NextNode<T> (data);

  while (true) {
    NextNode<T>* currentTail = tail.load ();
    NextNode<T>* nextNodeOfTail = currentTail->next.load();

    if (nextNodeOfTail == nullptr) {
      if (currentTail->next.compare_exchange_strong(nextNodeOfTail, currentNode)) {
        tail.compare_exchange_strong(currentTail, currentNode);

        return;
      }
    } else {
      tail.compare_exchange_strong(currentTail, nextNodeOfTail);
    }
  }
  }
  void push (T&& data) {
      NextNode<T>* currentNode = new NextNode<T> (std::move (data));

  while (true) {
    NextNode<T>* currentTail = tail.load ();
    NextNode<T>* nextNodeOfTail = currentTail->next.load();

    if (nextNodeOfTail == nullptr) {
      if (currentTail->next.compare_exchange_strong(nextNodeOfTail, currentNode)) {
        tail.compare_exchange_strong(currentTail, currentNode);

        return;
      }
    } else {
      tail.compare_exchange_strong(currentTail, nextNodeOfTail);
    }
  }
  }

  ThreadSafeQueue () {
    NextNode<T>* dummyNode = new NextNode<T> (nullptr);
    head.store (dummyNode);
    tail.store (dummyNode);
  }

private:

  std::atomic<NextNode<T>*> head, tail;
};
#endif //THREAD_SAFE_QUEUE_H


