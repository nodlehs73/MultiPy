

#ifndef TENSOR_H
#define TENSOR_H

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/operators.h>

#include <utility>
#include <cmath>
#include <algorithm>
#include <vector>
#include <numeric>
#include <thread>
#include <optional>
#include <future>

#include "ThreadPool.h"

namespace py = pybind11;

template<typename T>
class Tensor {
public:

  Tensor (const py::list& list) {
    std::vector<std::size_t> shapeRef;

    getSizeRef (list, shapeRef);
    checkPyListDim (list, shapeRef);

    initFromShape (shapeRef);
    flattenPyList (list, data_);
  }

  Tensor (const std::vector<std::size_t> &shape, const T &initVal) {
    initFromShape (shape);
    setAll (initVal);
  }

  Tensor () = default;
  Tensor (const Tensor& other) = default;
  Tensor (Tensor&& other) = default;
  ~Tensor() = default;
  Tensor& operator = (const Tensor& other) = default;
  Tensor& operator = (Tensor&& other) = default;

  typename std::vector<T>::iterator begin() { return data_.begin();  }
  typename std::vector<T>::iterator end() { return data_.end();  }

  std::size_t getIndex (const std::vector<std::size_t> &indices) const {
    if (indices.size() != shape_.size()) {
      throw "Wrong number of indices";
    }

    std::size_t index = 0;
    for (int i = 0; i < indices.size(); ++i) {
      index += suffixProd_[i] * indices[i];
    }

    if (index > data_.size()) {
      throw "Index out of range\n";
    }
    return index;
  }

  Tensor log () const {
    Tensor copyTensor (*this);

    copyTensor.applyLog ();

    return copyTensor;
  }

  Tensor exp () const {
    Tensor copyTensor (*this);

    copyTensor.applyExp ();

    return copyTensor;
  }

  Tensor sin () const {
    Tensor copyTensor (*this);

    copyTensor.applySin ();

    return copyTensor;
  }

  Tensor cos () const {
    Tensor copyTensor (*this);

    copyTensor.applyCos ();

    return copyTensor;
  }

  T max () {
    auto myMax = [biggest = std::optional<T> {}] (const T& value) mutable -> std::optional<T> {
      if (!biggest || value > biggest) {
        *biggest = value;
      }

      return biggest;
    };

    FutureVector futureVector = splitAndGetFutureVector (myMax);

    std::optional<T> biggestElement;
    for (auto& future : futureVector) {
      biggestElement = myMax (*future.get ());
    }

    return *biggestElement;
  }

  T min () {
    auto myMin = [smallest = std::optional<T> {}] (const T& value) mutable -> std::optional<T> {
      if (!smallest || value < smallest) {
        *smallest = value;
      }

      return smallest;
    };

    FutureVector futureVector = splitAndGetFutureVector (myMin);

    std::optional<T> smallestElement;
    for (auto& future : futureVector) {
      smallestElement = myMin (*future.get ());
    }

    return *smallestElement;
  }

  T sum () {
    auto mySum = [runningSum = std::optional<T> {0}] (T& value) mutable -> std::optional<T> {
      *runningSum += value;

      return runningSum;
    };

    FutureVector futureVector = splitAndGetFutureVector (mySum);

    T sum = 0;
    for (auto& future : futureVector) {
      sum += *future.get();
    }

    return sum;
  }

  T mean () {
    return sum () / static_cast<T> (data_.size());
  }

  Tensor operator + (T scalar) const {
    Tensor copyTensor (*this);

    copyTensor.applyAddition (scalar);

    return copyTensor;
  }

  Tensor operator + (const Tensor& other) const {
    if (shape_ != other.shape_) {
      throw "Shapes don't match on addition operation between tensors";
    }

    Tensor copyTensor (*this);

    copyTensor.applyAddition (other);

    return copyTensor;
  }

  Tensor& operator += (const Tensor& other) {
    if (!checkShapes (other)) {

      throw "Shapes don't match on subtraction between tensors";
    }

    applyAddition(other);

    return *this;
  }

  Tensor& operator += (const T scalar) {
    applyAddition (scalar);

    return *this;
  }

  Tensor operator * (T scalar) const {
    Tensor copyTensor (*this);

    copyTensor.applyMultiplication (scalar);

    return copyTensor;
  }

  Tensor operator * (const Tensor& other) const {
    if (shape_ != other.shape_) {
      throw "Shapes don't match on multiplication between tensors";
    }

    Tensor copyTensor (*this);

    copyTensor.applyMultiplication (other);

    return copyTensor;
  }
  Tensor& operator *= (const Tensor& other) {
    if (!checkShapes (other)) {
      throw "Shapes don't match on subtraction between tensors";
    }

    applyMultiplication(other);

    return *this;
  }

  Tensor& operator *= (const T scalar) {
    applyMultiplication (scalar);

    return *this;
  }

  Tensor operator / (T scalar) const {
    Tensor copyTensor (*this);

    copyTensor.applyDivision (*this);

    return copyTensor;
  }

  Tensor operator / (const Tensor &other) const {
    if (shape_ != other.shape_) {
      throw "Shapes don't match on division between tensors";
    }

    Tensor copyTensor (*this);

    copyTensor.applyDivision (other);

    return copyTensor;
  }

  Tensor& operator /= (const Tensor& other) {
    if (!checkShapes (other)) {
      throw "Shapes don't match on subtraction between tensors";
    }

    applyDivision(other);

    return *this;
  }

  Tensor& operator /= (const T scalar) {
    applyDivision (scalar);

    return *this;
  }


  Tensor operator - (T scalar) const {
    Tensor copyTensor(*this);

    copyTensor.applySubtraction (scalar);

    return copyTensor;
  }

  Tensor operator - (const Tensor& other) const {
    if (shape_ != other.shape_) {
      throw "Shapes don't match on subtraction between tensors";
    }

    Tensor copyTensor (*this);

    copyTensor.applySubtraction (other);

    return copyTensor;
  }

  Tensor& operator -= (const Tensor& other) {
    if (!checkShapes (other)) {
      throw "Shapes don't match on subtraction between tensors";
    }

    applySubtraction(other);

    return *this;
  }

  Tensor& operator -= (const T scalar) {
    applySubtraction (scalar);

    return *this;
  }

  Tensor matrixMultiplication (Tensor& other) {
    if (getDimensions() != 2 || other.getDimensions() != 2) {
      throw "Matrix multiplication is not supported for tensors of dimensions different than 2!";
    }

    if (shape_[1] != other.shape_[0]) {
      throw "Matrices are 2D, but their dimensions don't match for matrix multiplication";
    }

    const std::size_t numRows = shape_[0], numColumns = other.shape_[1];

    Tensor result ({numRows, numColumns}, 0);

    for (std::size_t i = 0; i < numRows; ++i) {
      for (std::size_t j = 0; j < numColumns; ++j) {
        T& resultRef = result[{i, j}];
        for (std::size_t k = 0; k < numColumns; ++k) {
          resultRef += (*this)[{i, k}] * other[{k, j}];
        }
      }
    }

    return result;
  }

  T& operator [] (const std::vector<std::size_t> &indices) {
    const std::size_t index = getIndex (indices);

    return data_[index];
  }

  T& operator [] (const std::size_t index) {
    if (index >= data_.size()) {
      throw "Index out of range";
    }

    return data_[index];
  }

  void setItem (py::tuple tuple, T value) {
    auto [positions, _] = getFlatPositionsAndCompressedShape(tuple);
    
    for (auto& position : positions) {
      data_[position] = value;
    }
  }

  Tensor getItem (py::tuple tuple) {
    auto [positions, compressedShape] = getFlatPositionsAndCompressedShape(tuple);

    Tensor newTensor {compressedShape, 0};

    std::size_t newTensorPosition = 0;
    for (const auto& position : positions) {
      newTensor[newTensorPosition] = data_[position];

      ++newTensorPosition;
    }

    return newTensor;
  }

  std::string to_string () {
    std::string tensorRepresentation;
    if (shape_.size() == 1 || shape_.size() != 2) {
      tensorRepresentation = buildTensorRepresentation (getShapeString(), getSizeString(),
          flattenDataRepresentation());
    } else if (shape_.size() == 2) {
      tensorRepresentation = buildTensorRepresentation (getShapeString(), getSizeString(),
          twoDimRepresentation());
    }

    return tensorRepresentation;
  }


  std::size_t getDataSize () const {
    return data_.size();
  }

  std::size_t getDimensions () const {
    return shape_.size();
  }


private:
  inline static const std::size_t availableCores = std::thread::hardware_concurrency();
  inline static ThreadPool threadPool {availableCores};
  inline static const std::string dimNotMatchError = "Dimension do not match when trying to build the Tensor";
  inline static const std::string emptyListError = "Cannot have empty lists or sublists when building a Tensor";

  std::vector<std::size_t> shape_;
  std::vector<std::size_t> suffixProd_;
  std::vector<T> data_;

  void initFromShape (const std::vector<std::size_t> &shape) {
    shape_ = shape;

    suffixProd_.resize(shape_.size());
    suffixProd_.back() = 1;

    for (int i = (int) suffixProd_.size() - 2; i >= 0; --i) {
      suffixProd_[i] = suffixProd_[i + 1] * shape[i + 1];
    }

    data_.reserve (getSize());
  }

  std::size_t getSize () const {
    return std::accumulate (shape_.begin(), shape_.end(), (std::size_t) 1,
        std::multiplies<std::size_t> ());
  }

  void setAll (const T& initVal) {
    const std::size_t size = getSize();

    for (std::size_t i = 0; i < size; ++i) {
      data_.emplace_back (initVal);
    }
  }

  using FutureVector = std::vector<std::future<std::optional<T>>>;
  using dataIter = typename std::vector<T>::iterator;

  FutureVector splitAndGetFutureVector (std::function<std::optional<T>(T&)> func, std::size_t splits = availableCores) {
    FutureVector futureVector;

    const std::size_t blockLen = std::max (static_cast<std::size_t>(1), data_.size() / splits);
    // aici poate sa se reurneze lungime de splits + 1
    //
    for (int i = 0; i < data_.size(); i += blockLen) {
      std::size_t indexBegin = i, indexEnd = std::min (data_.size() - 1, static_cast<std::size_t> (i + blockLen - 1));
      dataIter iterBegin = data_.begin() + indexBegin, iterEnd = data_.begin() + indexEnd;

      futureVector.emplace_back (threadPool.submit(std::bind (&Tensor<T>::applyFunc, this, iterBegin, iterEnd, func)));
    }

    return futureVector;
  }

  std::optional<T> applyFunc (dataIter begin, dataIter end, std::function<std::optional<T>(T&)> func) {
    std::optional<T> accumResult;

    for (dataIter valueIter = begin; valueIter <= end; ++valueIter) {
       accumResult = func (*valueIter);
    }

    return accumResult;
  }

  std::string getShapeString () const {
    std::string shapeRepresentation = "(";

    for (std::size_t value : shape_) {
     shapeRepresentation += std::to_string (value) + " ";
    }

    shapeRepresentation.pop_back();
    shapeRepresentation += ")";

    return shapeRepresentation;
  }


  std::string flattenDataRepresentation () const {
    std::string flatDataRepresentation = "[";

    for (std::size_t value : data_) {
      flatDataRepresentation += std::to_string (value) + " ";
    }

    flatDataRepresentation.pop_back();
    flatDataRepresentation += "]";

    return flatDataRepresentation;
  }

  std::string twoDimRepresentation () const {
    std::string representation = "\n[\n";

    for (int i = 0; i < shape_[0]; ++i) {
      std::string flatData = "[";

      for (int j = 0; j < shape_[1]; ++j) {
        T value = data_[getIndex ({(std::size_t)i, (std::size_t)j})];
        flatData += std::to_string (value) + " ";
      }

      flatData.pop_back();
      flatData += "]";

      representation += flatData + "\n";
    }
    representation += "]";

    return representation;
  }

  std::string getSizeString () const {
    return std::to_string (data_.size());
  }

  std::string buildTensorRepresentation (const std::string &shape, const std::string &size, const std::string &data) {
    return std::format (
    "Tensor (\n"
    "Shape: {}\n"
    "Size: {}\n"
    "Data: {}\n", shape, size, data);
  }

    void applyLog () {
    auto myLog = [] (T& value) -> std::optional<T> {
      value = std::log (value);

      return std::nullopt;
    };

    FutureVector futureVector = splitAndGetFutureVector(myLog);
    for (auto& future : futureVector) {
      future.get();
    }
  }

  void applyExp () {
    auto myExp = [] (T& value) -> std::optional<T> {
      value = std::exp (value);

      return std::nullopt;
    };

    FutureVector futureVector = splitAndGetFutureVector(myExp);
    for (auto& future : futureVector) {
      future.get();
    }
  }

  void applySin () {
    auto mySin = [] (T& value) -> std::optional<T> {
      value = std::sin (value);

      return std::nullopt;
    };

    FutureVector futureVector = splitAndGetFutureVector(mySin);
    for (auto& future : futureVector) {
      future.get();
    }
  }

  void applyCos () {
    Tensor copyTensor (*this);

    auto myCos = [] (T& value) -> std::optional<T> {
      value = std::cos (value);

      return std::nullopt;
    };

    FutureVector futureVector = splitAndGetFutureVector(myCos);
    for (auto& future : futureVector) {
      future.get();
    }
  }



  void applyMultiplication (T scalar) {
    auto myMult = [scalar = scalar] (T& value) -> std::optional<T> {
      value *= scalar;

      return std::nullopt;
    };

    FutureVector futureVector = splitAndGetFutureVector (myMult);

    for (auto& future : futureVector) {
      future.get();
    }
  }

  void applyMultiplication (const Tensor& other) {
    std::transform (data_.begin (), data_.end (), other.data_.begin(), data_.begin(),
        [] (T a, T b) {
        return a * b;
    });
  }

  void applyDivision (T scalar) {
     auto myDiv = [scalar = scalar] (T& value) -> std::optional<T> {
      value /= scalar;

      return std::nullopt;
    };

    FutureVector futureVector = splitAndGetFutureVector (myDiv);

    for (auto& future : futureVector) {
      future.get();
    }

  }

  void applyDivision (const Tensor& other) {
    std::transform (data_.begin (), data_.end(), other.data_.begin(), data_.begin(),
        [] (T a, T b) {
        return a / b;
    });
  }

  void applyAddition (T scalar) {
     auto myAdd = [scalar = scalar] (T& value) -> std::optional<T> {
      value += scalar;

      return std::nullopt;
    };

    FutureVector futureVector = splitAndGetFutureVector (myAdd);

    for (auto& future : futureVector) {
      future.get();
    }

  }

  void applyAddition (const Tensor& other) {
    std::transform (data_.begin(), data_.end(), other.data_.begin(), data_.begin(),
        [] (T a, T b) {
        return a + b;
    });
  }

  void applySubtraction (T scalar) {
     auto mySub = [scalar = scalar] (T& value) -> std::optional<T> {
      value -= scalar;

      return std::nullopt;
    };

    FutureVector futureVector = splitAndGetFutureVector (mySub);

    for (auto& future : futureVector) {
      future.get();
    }
  }

  void applySubtraction (const Tensor& other) {
    std::transform (data_.begin(), data_.end(), other.data_.begin(), data_.begin(),
        [] (T a, T b) {

        return a - b;
    });
  }

  void checkPyListDim (py::handle handle, std::vector<std::size_t>& sizeRef, std::size_t depth = 0) {
    if (!py::isinstance<py::list> (handle)) {
      if (depth == sizeRef.size()) {
        return;
      } else {
        throw dimNotMatchError;
      }
    }

    py::list list = handle.cast<py::list> ();

    if (depth >= sizeRef.size() || sizeRef[depth] != list.size()) {
      throw dimNotMatchError;
    }

    for (const auto& subList : list) {
      checkPyListDim(subList, sizeRef, depth + 1);
    }
  }

  void flattenPyList (py::handle handle, std::vector<T>& data) {
    py::list list = handle.cast<py::list> ();

    for (const auto& subList : list) {
      if (py::isinstance<py::list> (subList)) {
        flattenPyList(subList, data);
      } else {
        data.push_back (subList.cast<T> ());
      }
    }
  }

  void getSizeRef (py::handle handle, std::vector<std::size_t>& sizeRef) {
    if (!py::isinstance<py::list> (handle)) {
      return;
    }

    py::list list = handle.cast<py::list> ();

    if (list.size() == 0) {
      throw emptyListError;
    }

    sizeRef.push_back (list.size());

    getSizeRef (list[0], sizeRef);
  }

  bool checkShapes (const Tensor& other) const {
    return shape_ == other.shape_;
  }

  std::pair<std::vector<std::size_t>, std::vector<std::size_t>> getFlatPositionsAndCompressedShape (py::tuple positionTuple) {
    std::vector<std::vector<std::size_t>> positions = getPositionsOfPyTuple(positionTuple);

    std::vector<std::size_t> flatPositions;

    getIndicesInData(positions, 0, 0, flatPositions);

    return {flatPositions, getCompressedShape(positions)};
  }

  std::vector<std::vector<std::size_t>> getPositionsOfPyTuple (py::tuple positionTuple) {
    const std::size_t tupleLength = py::len (positionTuple);
    const std::size_t numDimensions = getDimensions();

    if (tupleLength > numDimensions) {
      throw "The length of the tuple exceeds the number of dimensions";
    }


    std::vector<std::vector<std::size_t>> positions (numDimensions);

    for (std::size_t i = 0; i < numDimensions; ++i) {
      if (i >= tupleLength) {
        std::vector<std::size_t> &vec = positions[i];
        vec.resize (shape_[i]);
        iota (vec.begin(), vec.end(), 0);
      } else {
        py::handle handle = positionTuple[i];

        if (py::isinstance<py::slice> (handle)) {
          py::slice slice = handle.cast<py::slice> ();

          positions[i] = getVectorFromSlice (slice, shape_[i]);
        } else if (py::isinstance <py::int_> (handle)) {
          std::cout <<  (handle.cast<size_t> ()) << '\n';
          positions[i] = {handle.cast<size_t> ()};
        } else {
          throw "Unsupported argument given";
        }
      }
    }

    return positions;
  }

  std::vector<std::size_t> getVectorFromSlice (py::slice slice, const std::size_t length) {
    ssize_t start, stop, step, sliceLength;

    slice.compute(length, &start, &stop, &step, &sliceLength);

    std::vector<std::size_t> vec (sliceLength);

    for (int i = 0; i < sliceLength; ++i) {
      vec[i] = start + i * step;

    }

    return vec;
  }

  std::vector<std::size_t> getCompressedShape (const std::vector<std::vector<std::size_t>> &positions) {
    std::vector<std::size_t> compressedShape;

    for (const auto& position : positions) {
      if (position.size() > 1) {
        compressedShape.push_back (position.size());
      }
    }

    return compressedShape;
  }

  void getIndicesInData (const std::vector<std::vector<std::size_t>> &positions, std::size_t index, std::size_t dimension, std::vector<std::size_t>& indices) {
    if (dimension == getDimensions()) {

      indices.emplace_back (index);

      return;
    }

    for (const auto& position : positions[dimension]) {
      index += position * suffixProd_[dimension];
      getIndicesInData(positions, index, dimension + 1, indices);
    }
  }
};

#endif //TENSOR_H


