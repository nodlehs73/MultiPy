import mnumpy as np
import numpy
import time


a = np.zeros ([100000000]) + 5
start = time.time ()
a.log()

print (time.time() - start)
