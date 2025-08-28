
#include "../include/HazardPointerReclaimer.h"


void HazardPointerReclaimer::reclaim_later (ReclaimerNode *ptr) {
  ptr->next = head.load();
  while (!head.compare_exchange_weak (ptr->next, ptr));
}

bool HazardPointerReclaimer::isHazardous(const void *ptr) {
  for (int i = 0; i < HazardPointerContainer::MAX_THREADS; ++i) {
    if (HazardPointerContainer::hazardPointerContainer[i].pointer.load() == ptr) {
      return true;
    }
  }

  return false;
}

void HazardPointerReclaimer::reclaimNodesWithNoHazards() {
  ReclaimerNode* currentNode = HazardPointerReclaimer::head.exchange(nullptr);

  while (currentNode) {
    ReclaimerNode* nextNode = currentNode->next;

    if (isHazardous(currentNode->data)) {
      reclaim_later(currentNode);
    } else {
      delete currentNode;
    }

    currentNode = nextNode;
  }

}

std::atomic<ReclaimerNode*> HazardPointerReclaimer::head;
