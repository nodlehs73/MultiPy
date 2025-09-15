#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/operators.h>
#include <pybind11/numpy.h>
#include "../include/ThreadPool.h"
#include <functional>
#include "../include/FunctionWrapper.h"
#include <vector>
#include "../include/Tensor.h"


namespace py = pybind11;


template<typename T>
void bindTensor (py::module& m, const std::string& className) {
  py::class_<Tensor<T>> (m, className.c_str())
    .def (py::init<> ())
    .def (py::init<const py::list&> ())
    .def (py::init<const Tensor<T>&> ())

    .def (py::self + T(), py::call_guard<py::gil_scoped_release>())
    .def (py::self - T(), py::call_guard<py::gil_scoped_release>())
    .def (py::self * T(), py::call_guard<py::gil_scoped_release>())
    .def (py::self / T(), py::call_guard<py::gil_scoped_release>())
   
    .def (py::self + py::self, py::call_guard<py::gil_scoped_release>())
    .def (py::self - py::self, py::call_guard<py::gil_scoped_release>())
    .def (py::self * py::self, py::call_guard<py::gil_scoped_release>())
    .def (py::self / py::self, py::call_guard<py::gil_scoped_release>())
    
    .def (py::self += T(), py::call_guard<py::gil_scoped_release>())
    .def (py::self -= T(), py::call_guard<py::gil_scoped_release>())
    .def (py::self *= T(), py::call_guard<py::gil_scoped_release>())
    .def (py::self /= T(), py::call_guard<py::gil_scoped_release>())
   
    .def (py::self += py::self, py::call_guard<py::gil_scoped_release>())
    .def (py::self -= py::self, py::call_guard<py::gil_scoped_release>())
    .def (py::self *= py::self, py::call_guard<py::gil_scoped_release>())
    .def (py::self /= py::self, py::call_guard<py::gil_scoped_release>())
    

    .def ("__repr__", &Tensor<T>::to_string)
    .def ("__str__", &Tensor<T>::to_string)

    .def ("log", &Tensor<T>::log, py::call_guard<py::gil_scoped_release>())
    .def ("exp", &Tensor<T>::exp, py::call_guard<py::gil_scoped_release>())
    .def ("sin", &Tensor<T>::sin, py::call_guard<py::gil_scoped_release>())
    .def ("cos", &Tensor<T>::cos, py::call_guard<py::gil_scoped_release>())
    
    .def ("max", &Tensor<T>::max, py::call_guard<py::gil_scoped_release>())
    .def ("min", &Tensor<T>::min, py::call_guard<py::gil_scoped_release>())
    .def ("mean", &Tensor<T>::mean, py::call_guard<py::gil_scoped_release>())
    .def ("sum", &Tensor<T>::sum, py::call_guard<py::gil_scoped_release>())

    .def ("__len__", &Tensor<T>::getDataSize)
    .def ("__matmul__", &Tensor<T>::matrixMultiplication)
    .def ("matmul_parallel", &Tensor<T>::matrixMultiplicationParallel, py::call_guard<py::gil_scoped_release>())
    .def ("matmul_parallel_naive", &Tensor<T>::matrixMultiplicationParallelNaive, py::call_guard<py::gil_scoped_release>())
    .def ("__getitem__", &Tensor<T>::getItem)
    .def ("__setitem__", &Tensor<T>::setItem);
}

PYBIND11_MODULE(mnumpy, m) {
  bindTensor<int> (m, "array_i32");
  bindTensor<long long> (m, "array_i64");
  bindTensor<float> (m, "array_f32");
  bindTensor<double> (m, "array_f64");
  
  m.def ("array", [] (const py::list list, const std::string& dtype = "float32") {
    if (dtype == "int32") {
      return py::cast(Tensor<int> (list));
    } else if (dtype == "float32") {
      return py::cast (Tensor<float> (list));
    } else if (dtype == "float64") {
      return py::cast (Tensor<double> (list));
    } else if (dtype == "int64") {
      return py::cast (Tensor<long long> (list));
    }

    throw "Invalid dtype";
  }, py::arg ("list"), py::arg ("dtype") = "float32");
  m.def ("ones", [] (const std::vector<std::size_t> &shape, const std::string& dtype = "float32") {
      if (dtype == "int32") {
        return py::cast (Tensor<int> (shape, 1));
      } else if (dtype == "float32") {
        return py::cast (Tensor<float>(shape, 1.0f));
      } else if (dtype == "float64") {
        return py::cast (Tensor<double> (shape, 1.0));
      } else if (dtype == "int64") {
        return py::cast (Tensor<long long> (shape, 1));
      } 
      
      throw "Invalid dtype";
  }, py::arg ("shape"), py::arg ("dtype") = "float32");

  m.def ("zeros", [] (const std::vector<std::size_t> &shape, const std::string& dtype = "float32") {
      if (dtype == "int32") {
        return py::cast (Tensor<int> (shape, 0));
      } else if (dtype == "float32") {
        return py::cast (Tensor<float> (shape, 0.0f));
      } else if (dtype == "float64") {
        return py::cast (Tensor<double> (shape, 0.0));
      } else if (dtype == "int64") {
        return py::cast (Tensor<long long>(shape, 0));
      } 
      
      throw "Invalid dtype";
  }, py::arg ("shape"), py::arg ("dtype") = "float32");

  m.def ("full", [] (const std::vector<std::size_t> &shape, py::object fillValue, const std::string& dtype = "float32") {
      if (dtype == "int32") {
        return py::cast (Tensor<int> (shape, fillValue.cast<int>()));
      } else if (dtype == "float32") {
        return py::cast (Tensor<float>(shape, fillValue.cast<float>()));
      } else if (dtype == "float64") {
        return py::cast (Tensor<double> (shape, fillValue.cast<double>()));
      } else if (dtype == "int64") {
        return py::cast (Tensor<long long> (shape, fillValue.cast<long long> ()));
      } 
      
      throw "Invalid dtype";
  }, py::arg ("shape"), py::arg("fillValue"), py::arg ("dtype") = "float32");

}
