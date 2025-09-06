import numpy as np

matrixA_values = [[1, 2, 13], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
matrixB_values = [13, 14, 15, 16]


# initialize matrices A and B
matrixA = np.array(matrixA_values)
matrixA_transposed = matrixA.T
matrixB = np.array(matrixB_values)

# create variable vector x
x1 = 1
x2 = 0
x3 = 0
x_old = np.array([x1, x2, x3])

grad = 2 * np.matmul(matrixA_transposed, (np.matmul(matrixA, x_old) - matrixB))
stepsize = 0.000000001
stepsize = 0.0001
epsilon = 1e-7

x_new = (x_old - stepsize*grad)

while (np.linalg.norm(x_new - x_old) > epsilon):
    x_old = x_new
    grad = np.matmul(matrixA_transposed, (np.matmul(matrixA, x_old) - matrixB))
    x_new = (x_old - stepsize*grad)

det = np.linalg.det(np.matmul(matrixA_transposed, matrixA))
print(det)
ATA_inv = np.linalg.inv(np.matmul(matrixA_transposed, matrixA))
ATb = np.matmul(matrixA_transposed, matrixB)
analytical_solution = np.matmul(ATA_inv, ATb)

print(x_old)
print(analytical_solution)
