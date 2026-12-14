
import numpy as np
array = np.array([[1,2,3,4],[5,6,7,8],[9,10,11,12],
                   [13,14,15,16],[17,18,19,20]])

print(array[:,2])
print(array.ndim)
print(array.shape)
print(array + 1)
print(np.sqrt(array))

array1 = np.array([[1,2,3]])
array2 = np.array([[1],[2],[3]])
print(array1.shape)
print(array2.shape)
print(array1 * array2)