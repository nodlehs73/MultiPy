#include "../include/HazardPointerOwner.h"
#include "../include/HazardPointerContainer.h"
#include <iostream>

HazardPointerOwner::HazardPointerOwner () {
//  std::lock_guard<std::mutex> lock_ (HazardPointerContainer::containerMutex);
  std::thread::id oldId, emptyState;
  bool found = false;
  
  for (int i = 0; i < HazardPointerContainer::MAX_THREADS; ++i) {
    if (HazardPointerContainer::hazardPointerContainer[i].thread_id.compare_exchange_strong(
    oldId, std::this_thread::get_id())) {
      
      found = true;
      hazardPointer = &HazardPointerContainer::hazardPointerContainer[i];
      break;
    } else {
      oldId = emptyState;
    }
  }
  if (!found) {
    std::cout << oldId << '\n';
    for (int i = 0; i < HazardPointerContainer::MAX_THREADS; ++i) {
      std::cout << HazardPointerContainer::hazardPointerContainer[i].thread_id.load() << ' ';
    }
    std::cout << "DONe\n";
    throw std::runtime_error ("Couldn't find an empty hazard pointer in the container");
  }
}

std::atomic<void*>& HazardPointerOwner::getHazardPointerOwner () {
  thread_local HazardPointerOwner hazardPointerOwner;
  return hazardPointerOwner.getPointer();
}

bool HazardPointerOwner::isHazardous(void *ptr) {
  for (int i = 0; i < HazardPointerContainer::MAX_THREADS; ++i) {
    if (HazardPointerContainer::hazardPointerContainer[i].pointer.load() == ptr) {
      return true;
    }
  }

  return false;
}


std::atomic<void*>& HazardPointerOwner::getPointer () const {
  return hazardPointer->pointer;
}

