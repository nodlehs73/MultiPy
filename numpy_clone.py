import math
from typing import List, Tuple, Union, Optional, Any

class Array:
    
    def __init__(self, data, dtype=float, shape=None):
        if isinstance(data, (list, tuple)):
            self._init_from_nested_list(data, dtype)
        elif isinstance(data, (int, float)):
            if shape is None:
                raise ValueError("Shape must be provided for scalar initialization")
            self.shape = tuple(shape)
            self.ndim = len(self.shape)
            self.size = self._calculate_size(self.shape)
            self.data = [dtype(data)] * self.size
            self.dtype = dtype
        else:
            raise TypeError("Unsupported data type for Array initialization")
    
    def _init_from_nested_list(self, data, dtype):
        """Initialize array from nested list structure"""
        self.shape = self._get_shape(data)
        self.ndim = len(self.shape)
        self.size = self._calculate_size(self.shape)
        self.data = []
        self.dtype = dtype
        self._flatten_data(data)
    
    def _get_shape(self, data) -> Tuple[int, ...]:
        """Get shape of nested list structure"""
        shape = []
        current = data
        while isinstance(current, (list, tuple)):
            shape.append(len(current))
            if len(current) > 0:
                current = current[0]
            else:
                break
        return tuple(shape)
    
    def _flatten_data(self, data):
        if isinstance(data, (list, tuple)):
            for item in data:
                self._flatten_data(item)
        else:
            self.data.append(self.dtype(data))
    
    def _calculate_size(self, shape: Tuple[int, ...]) -> int:
        size = 1
        for dim in shape:
            size *= dim
        return size
    
    def _get_index(self, indices) -> int:
        if not isinstance(indices, tuple):
            indices = (indices,)
        
        if len(indices) != self.ndim:
            raise IndexError(f"Expected {self.ndim} indices, got {len(indices)}")
        
        flat_index = 0
        multiplier = 1
        
        for i in range(self.ndim - 1, -1, -1):
            if indices[i] < 0:
                indices = indices[:i] + (self.shape[i] + indices[i],) + indices[i+1:]
            if indices[i] >= self.shape[i]:
                raise IndexError(f"Index {indices[i]} out of bounds for dimension {i} with size {self.shape[i]}")
            flat_index += indices[i] * multiplier
            multiplier *= self.shape[i]
        
        return flat_index
    
    def _get_multi_indices(self, flat_index: int) -> Tuple[int, ...]:
        indices = []
        remaining = flat_index
        
        for i in range(self.ndim - 1, -1, -1):
            dim_size = self.shape[i]
            indices.append(remaining % dim_size)
            remaining //= dim_size
        
        return tuple(reversed(indices))
    
    def __getitem__(self, key):
        if isinstance(key, tuple):
            flat_index = self._get_index(key)
            return self.data[flat_index]
        else:
            flat_index = self._get_index((key,) if self.ndim > 1 else key)
            return self.data[flat_index]
    
    def __setitem__(self, key, value):
        if isinstance(key, tuple):
            flat_index = self._get_index(key)
            self.data[flat_index] = self.dtype(value)
        else:
            flat_index = self._get_index((key,) if self.ndim > 1 else key)
            self.data[flat_index] = self.dtype(value)
    
    def __add__(self, other):
        if isinstance(other, Array):
            if self.shape != other.shape:
                raise ValueError("Array shapes must match for addition")
            result_data = [a + b for a, b in zip(self.data, other.data)]
        else:
            result_data = [x + other for x in self.data]
        
        result = Array.__new__(Array)
        result.shape = self.shape
        result.ndim = self.ndim
        result.size = self.size
        result.data = result_data
        result.dtype = self.dtype
        return result
    
    def __radd__(self, other):
        return self.__add__(other)
    
    def __sub__(self, other):
        if isinstance(other, Array):
            if self.shape != other.shape:
                raise ValueError("Array shapes must match for subtraction")
            result_data = [a - b for a, b in zip(self.data, other.data)]
        else:
            result_data = [x - other for x in self.data]
        
        result = Array.__new__(Array)
        result.shape = self.shape
        result.ndim = self.ndim
        result.size = self.size
        result.data = result_data
        result.dtype = self.dtype
        return result
    
    def __rsub__(self, other):
        result_data = [other - x for x in self.data]
        result = Array.__new__(Array)
        result.shape = self.shape
        result.ndim = self.ndim
        result.size = self.size
        result.data = result_data
        result.dtype = self.dtype
        return result
    
    def log (self):
        for i in range (len (self.data)):
            self.data[i] = math.log (self.data[i])

    def __mul__(self, other):
        if isinstance(other, Array):
            if self.shape != other.shape:
                raise ValueError("Array shapes must match for element-wise multiplication")
            result_data = [a * b for a, b in zip(self.data, other.data)]
        else:
            result_data = [x * other for x in self.data]
        
        result = Array.__new__(Array)
        result.shape = self.shape
        result.ndim = self.ndim
        result.size = self.size
        result.data = result_data
        result.dtype = self.dtype
        return result
    
    def __rmul__(self, other):
        return self.__mul__(other)
    
    def __truediv__(self, other):
        if isinstance(other, Array):
            if self.shape != other.shape:
                raise ValueError("Array shapes must match for division")
            result_data = [a / b for a, b in zip(self.data, other.data)]
        else:
            result_data = [x / other for x in self.data]
        
        result = Array.__new__(Array)
        result.shape = self.shape
        result.ndim = self.ndim
        result.size = self.size
        result.data = result_data
        result.dtype = self.dtype
        return result
    
    def __rtruediv__(self, other):
        result_data = [other / x for x in self.data]
        result = Array.__new__(Array)
        result.shape = self.shape
        result.ndim = self.ndim
        result.size = self.size
        result.data = result_data
        result.dtype = self.dtype
        return result
    
    def __pow__(self, other):
        if isinstance(other, Array):
            if self.shape != other.shape:
                raise ValueError("Array shapes must match for power operation")
            result_data = [a ** b for a, b in zip(self.data, other.data)]
        else:
            result_data = [x ** other for x in self.data]
        
        result = Array.__new__(Array)
        result.shape = self.shape
        result.ndim = self.ndim
        result.size = self.size
        result.data = result_data
        result.dtype = self.dtype
        return result
    
    def dot(self, other):
        if not isinstance(other, Array):
            raise TypeError("Matrix multiplication requires another Array")
        
        if self.ndim == 1 and other.ndim == 1:
            # Vector dot product
            if self.size != other.size:
                raise ValueError("Vector sizes must match for dot product")
            return sum(a * b for a, b in zip(self.data, other.data))
        
        elif self.ndim == 2 and other.ndim == 2:
            # Matrix multiplication
            if self.shape[1] != other.shape[0]:
                raise ValueError(f"Cannot multiply matrices of shapes {self.shape} and {other.shape}")
            
            result_shape = (self.shape[0], other.shape[1])
            result_data = [0.0] * (result_shape[0] * result_shape[1])
            
            for i in range(result_shape[0]):
                for j in range(result_shape[1]):
                    result_idx = i * result_shape[1] + j
                    for k in range(self.shape[1]):
                        self_idx = i * self.shape[1] + k
                        other_idx = k * other.shape[1] + j
                        result_data[result_idx] += self.data[self_idx] * other.data[other_idx]
            
            result = Array.__new__(Array)
            result.shape = result_shape
            result.ndim = 2
            result.size = result_shape[0] * result_shape[1]
            result.data = result_data
            result.dtype = self.dtype
            return result
        
        elif self.ndim == 2 and other.ndim == 1:
            # Matrix-vector multiplication
            if self.shape[1] != other.size:
                raise ValueError(f"Cannot multiply matrix of shape {self.shape} with vector of size {other.size}")
            
            result_data = []
            for i in range(self.shape[0]):
                row_sum = 0.0
                for j in range(self.shape[1]):
                    self_idx = i * self.shape[1] + j
                    row_sum += self.data[self_idx] * other.data[j]
                result_data.append(row_sum)
            
            result = Array.__new__(Array)
            result.shape = (self.shape[0],)
            result.ndim = 1
            result.size = self.shape[0]
            result.data = result_data
            result.dtype = self.dtype
            return result
        
        else:
            raise NotImplementedError("Matrix multiplication not implemented for these dimensions")
    
    def __matmul__(self, other):
        return self.dot(other)
    
    def reshape(self, new_shape):
        new_shape = tuple(new_shape)
        new_size = self._calculate_size(new_shape)
        
        if new_size != self.size:
            raise ValueError(f"Cannot reshape array of size {self.size} to shape {new_shape}")
        
        result = Array.__new__(Array)
        result.shape = new_shape
        result.ndim = len(new_shape)
        result.size = self.size
        result.data = self.data[:]  # Copy data
        result.dtype = self.dtype
        return result
    
    def transpose(self):
        if self.ndim != 2:
            raise NotImplementedError("Transpose only implemented for 2D arrays")
        
        new_shape = (self.shape[1], self.shape[0])
        result_data = [0] * self.size
        
        for i in range(self.shape[0]):
            for j in range(self.shape[1]):
                old_idx = i * self.shape[1] + j
                new_idx = j * self.shape[0] + i
                result_data[new_idx] = self.data[old_idx]
        
        result = Array.__new__(Array)
        result.shape = new_shape
        result.ndim = 2
        result.size = self.size
        result.data = result_data
        result.dtype = self.dtype
        return result
    
    @property
    def T(self):
        return self.transpose()
    

    def sum(self, axis=None):
        if axis is None:
            return sum(self.data)
        else:
            raise NotImplementedError("Axis parameter not yet implemented")
    
    def mean(self, axis=None):
        if axis is None:
            return sum(self.data) / self.size
        else:
            raise NotImplementedError("Axis parameter not yet implemented")
    
    def max(self):
        return max(self.data)
    
    def min(self):
        return min(self.data)
    
    def copy(self):
        result = Array.__new__(Array)
        result.shape = self.shape
        result.ndim = self.ndim
        result.size = self.size
        result.data = self.data[:]
        result.dtype = self.dtype
        return result
    
    def __str__(self):

        if self.ndim == 1:
            return f"[{', '.join(map(str, self.data))}]"
        elif self.ndim == 2:
            rows = []
            for i in range(self.shape[0]):
                row_start = i * self.shape[1]
                row_end = row_start + self.shape[1]
                row_data = self.data[row_start:row_end]
                rows.append(f"[{', '.join(map(str, row_data))}]")
            return "[" + ",\n ".join(rows) + "]"
        else:
            return f"Array(shape={self.shape}, data=[{', '.join(map(str, self.data[:10]))}{'...' if self.size > 10 else ''}])"
    
    def __repr__(self):
        return f"Array(shape={self.shape}, dtype={self.dtype.__name__})"



def zeros(shape, dtype=float):

    return Array(0, dtype=dtype, shape=shape)

def ones(shape, dtype=float):

    return Array(1, dtype=dtype, shape=shape)

def arange(start, stop=None, step=1, dtype=float):
    if stop is None:
        start, stop = 0, start
    
    data = []
    current = start
    while current < stop:
        data.append(dtype(current))
        current += step
    
    return Array(data, dtype=dtype)

def random_array(shape, dtype=float):
    import time
    seed = int(time.time() * 1000000) % 2147483647
    
    size = 1
    for dim in shape:
        size *= dim
    
    # Simple Linear Congruential Generator
    data = []
    for _ in range(size):
        seed = (1103515245 * seed + 12345) % 2147483647
        data.append(dtype(seed / 2147483647.0))
    
    return Array(data, dtype=dtype).reshape(shape)

def eye(n, dtype=float):
    """Create identity matrix"""
    data = []
    for i in range(n):
        for j in range(n):
            data.append(dtype(1.0 if i == j else 0.0))
    
    return Array(data, dtype=dtype).reshape((n, n))


# Benchmark functions
def benchmark_basic_operations(size=1000):

    import time
    
    print(f"Benchmarking basic operations with arrays of size {size}")
    print("-" * 50)
    
    a = random_array ((size, ))
    scalar = 3.14
    
    start = time.time()
    a.log()
    end = time.time()
    print(f"Array addition: {end - start:.4f} seconds")
    

def benchmark_matrix_multiplication(size=100):
    import time
    
    print(f"Benchmarking matrix multiplication with {size}x{size} matrices")
    print("-" * 50)
    
    a = random_array((size, size))
    b = random_array((size, size))
    
    start = time.time()
    c = a.dot(b)
    end = time.time()
    print(f"Matrix multiplication: {end - start:.4f} seconds")
    
    start = time.time()
    c = a @ b
    end = time.time()
    print(f"Matrix multiplication (@): {end - start:.4f} seconds")

if __name__ == "__main__":
    for i in range (20):
        benchmark_basic_operations (100000000)
