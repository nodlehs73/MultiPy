//
// Created by Chiper Andrei Alex on 7/19/25.
//

#ifndef HAZARDPOINTERRECLAIMER_H
#define HAZARDPOINTERRECLAIMER_H

#include "ReclaimerNode.h"
#include <atomic>

#include "../include/HazardPointerContainer.h"

class HazardPointerReclaimer {
public:

  static void reclaim_later (ReclaimerNode *ptr);

  template<typename T>
  static void reclaim_later (T* ptr) {
    ReclaimerNode* newNode = new ReclaimerNode (ptr);

    newNode->next = head.load();

    while (!head.compare_exchange_weak (newNode->next, newNode));
  }


  static void reclaimNodesWithNoHazards ();

  static bool isHazardous (const void *ptr);


private:
  static std::atomic<ReclaimerNode*> head;
};
#endif //HAZARDPOINTERRECLAIMER_H

