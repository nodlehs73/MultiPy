#include "../include/ThreadSafeQueue.h"
#include "../include/HazardPointerOwner.h"
#include "../include/HazardPointerReclaimer.h"

template<typename T>
ThreadSafeQueue<T>::ThreadSafeQueue() {
  NextNode<T>* dummyNode = new NextNode<T> (nullptr);
  head.store (dummyNode);
  tail.store (dummyNode);
}

template<typename T>
bool ThreadSafeQueue<T>::try_pop(T &result) {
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

template<typename T>
void ThreadSafeQueue<T>::push(T data) {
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

template<typename T>
void ThreadSafeQueue<T>::push(T&& data) {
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


