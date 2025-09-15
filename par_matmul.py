import os
from multiprocessing import Pool
from numpy_clone import Array, random_array

_B = None
_K = 0
_N = 0

def _init(b_data, k, n):
    global _B, _K, _N
    _B, _K, _N = b_data, k, n

def _multiply_rows(a_chunk):
    K, N, B = _K, _N, _B
    rows = len(a_chunk) // K
    out = [0.0] * (rows * N)
    for i in range(rows):
        a_base = i * K
        o_base = i * N
        for k in range(K):
            a = a_chunk[a_base + k]
            b_base = k * N
            for j in range(N):
                out[o_base + j] += a * B[b_base + j]
    return out

def parallel_dot(A, B, pool):
    M, K = A.shape
    N = B.shape[1]
    step = (M + pool._processes - 1) // pool._processes
    chunks = [A.data[r * K:min(r + step, M) * K] for r in range(0, M, step)]
    parts = pool.map(_multiply_rows, chunks)
    result = Array.__new__(Array)
    result.shape = (M, N)
    result.ndim = 2
    result.size = M * N
    result.data = [x for part in parts for x in part]
    result.dtype = A.dtype
    return result

def make_matrix(n, mul, add):
    return [[((i * mul + j * add) % 97) / 97.0 for j in range(n)] for i in range(n)]


if __name__ == "__main__":
    import json
    import sys
    import time

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 90
    workers = os.cpu_count()

    A = Array(make_matrix(n, 31, 17))
    B = Array(make_matrix(n, 13, 29))

    t = time.perf_counter()
    serial = A.dot(B)
    t_serial = time.perf_counter() - t

    with Pool(workers, initializer=_init, initargs=(B.data, n, n)) as pool:
        parallel_dot(A, B, pool)         
        times = []
        for _ in range(3):
            t = time.perf_counter()
            par = parallel_dot(A, B, pool)
            times.append(time.perf_counter() - t)
    t_par = min(times)

    err = max(abs(x - y) for x, y in zip(serial.data, par.data))
    print(f"n={n}  workers={workers}")
    print(f"serial   : {t_serial:.3f} s   (Array.dot, one run)")
    print(f"parallel : {t_par:.3f} s   (best of 3 after warm-up, speedup {t_serial / t_par:.2f}x)")
    print(f"max abs diff vs serial: {err}")
    print("RESULT " + json.dumps({
        "impl": "python-clone", "n": n, "workers": workers,
        "serial_s": t_serial, "parallel_s": t_par,
        "checksum": sum(par.data),
        "interpreter": sys.version.split()[0] + (" (PyPy)" if hasattr(sys, "pypy_version_info") else ""),
    }))
