//
// Created by Chiper Andrei Alex on 7/19/25.
//

#ifndef HAZARDPOINTEROWNER_H
#define HAZARDPOINTEROWNER_H

#include <atomic>
#include "HazardPointer.h"

class HazardPointerOwner {
public:

  HazardPointerOwner ();
  std::atomic<void*>& getPointer () const;
  static std::atomic<void*>& getHazardPointerOwner ();
  ~HazardPointerOwner() = default;

  static bool isHazardous (void *ptr);

private:

  HazardPointer* hazardPointer;

};
#endif //HAZARDPOINTEROWNER_H

