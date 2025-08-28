//
// Created by Chiper Andrei Alex on 7/19/25.
//

#ifndef HAZARDPOINTERCONTAINER_H
#define HAZARDPOINTERCONTAINER_H

#include "HazardPointer.h"
#include <mutex>

namespace HazardPointerContainer{
 // inline std::mutex containerMutex;
  constexpr int MAX_THREADS = 8;
  inline HazardPointer hazardPointerContainer[MAX_THREADS];

}

#endif //HAZARDPOINTERCONTAINER_H

