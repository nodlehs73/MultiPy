//
// Created by Chiper Andrei Alex on 7/27/25.
//

#ifndef FUNCTIONWRAPPER_H
#define FUNCTIONWRAPPER_H

#include <functional>
#include <memory>

class FunctionWrapper {
public:

  void operator () () const {
    functionPointer->call();
  }

  template<typename functionType>
  FunctionWrapper (functionType&& other) : functionPointer(new ImplementationType<functionType> (std::move (other))) {}

  FunctionWrapper (FunctionWrapper&& other) :
    functionPointer(std::move (other.functionPointer)) {}

  FunctionWrapper& operator = (FunctionWrapper&& other) {
    functionPointer = std::move (other.functionPointer);

    return *this;
  }

  FunctionWrapper () = default;
  FunctionWrapper (FunctionWrapper&) = delete;
  FunctionWrapper (const FunctionWrapper&) = delete;
  FunctionWrapper& operator = (FunctionWrapper&) = delete;


private:

  struct ImplementationBase {
    virtual void call () = 0;
    virtual ~ImplementationBase() = default;
  };

  std::unique_ptr<ImplementationBase> functionPointer;

  template<typename function_type>
  struct ImplementationType final : ImplementationBase {
    function_type wrappedFunction;

    void call () override {
      wrappedFunction();
    }

    ImplementationType (function_type&& other) :
      wrappedFunction(std::move (other))
    {}

    ~ImplementationType() = default;
  };
};

#endif //FUNCTIONWRAPPER_H

