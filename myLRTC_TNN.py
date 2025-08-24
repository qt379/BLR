import numpy as np
from numpy.linalg import inv as inv


def determine_truncation_point_no_hyperparams(singular_values):
    # 计算所有奇异值的总和，用于归一化
    total_sum = np.sum(singular_values)

    # 归一化奇异值，形成概率分布
    prob_dist = singular_values / total_sum

    # 计算每个奇异值的局部信息增益（负对数概率）
    local_entropy_contribution = -prob_dist * np.log(prob_dist + 1e-12)  # 防止 log(0)

    # 计算每个奇异值对信息量的累积贡献
    cumulative_entropy = np.cumsum(local_entropy_contribution)

    # 计算信息增益的变化率
    gain_changes = np.diff(cumulative_entropy) / cumulative_entropy[:-1]

    # 找到信息增益变化率明显减小的位置（拐点）
    truncation_point = np.argmax(gain_changes < 1e-2) + 1  # 找到变化率小于 0.1% 的地方

    return truncation_point


def calculate_truncated_nuclear_norm(mat):
  #  print(mat.shape)

    # 奇异值分解
    u, s, v = np.linalg.svd(mat, full_matrices=False)
    #print(s)
    # 确定截断点
    truncation_point = determine_truncation_point_no_hyperparams(s)
  #  print(truncation_point/mat.shape[0])
    print(mat.shape)
    return truncation_point/mat.shape[0]


def ten2mat(tensor, mode):
    return np.reshape(np.moveaxis(tensor, mode, 0), (tensor.shape[mode], -1), order = 'F')

def mat2ten(mat, tensor_size, mode):
    index = list()
    index.append(mode)
    for i in range(tensor_size.shape[0]):
        if i != mode:
            index.append(i)
    return np.moveaxis(np.reshape(mat, list(tensor_size[index]), order = 'F'), 0, mode)

def svt_tnn(mat, alpha, rho, theta):
    """This is a Numpy dependent singular value thresholding (SVT) process."""
    u, s, v = np.linalg.svd(mat, full_matrices = 0)
    vec = s.copy()
    vec[theta :] = s[theta :] - alpha / rho
    vec[vec < 0] = 0
    return u @ np.diag(vec) @ v

def svt_tnn(mat, alpha, rho, theta):
    tau = alpha / rho
    [m, n] = mat.shape
    if 2 * m < n:
        u, s, v = np.linalg.svd(mat @ mat.T, full_matrices = 0)
        s = np.sqrt(s)
        theta1=determine_truncation_point_no_hyperparams(s)
        theta=theta1
        idx = np.sum(s > tau)
        mid = np.zeros(idx)
        mid[:theta] = 1
        mid[theta:idx] = (s[theta:idx] - tau) / s[theta:idx]
        return (u[:, :idx] @ np.diag(mid)) @ (u[:, :idx].T @ mat)
    elif m > 2 * n:
        return svt_tnn(mat.T, alpha, rho, theta).T
    u, s, v = np.linalg.svd(mat, full_matrices = 0)
    idx = np.sum(s > tau)
    vec = s[:idx].copy()
    vec[theta:idx] = s[theta:idx] - tau
    return u[:, :idx] @ np.diag(vec) @ v[:idx, :]

def compute_rmse(var, var_hat):
    return np.sqrt(np.sum((var - var_hat) ** 2) / var.shape[0])

def compute_mape(var, var_hat):
    return np.sum(np.abs(var - var_hat) / var) / var.shape[0]


def myLRTC(dense_tensor, sparse_tensor, alpha, rho, theta, epsilon, maxiter):
    """Low-Rank Tenor Completion with Truncated Nuclear Norm, LRTC-TNN."""

    dim = np.array(sparse_tensor.shape)
    pos_missing = np.where(sparse_tensor == 0)
    pos_test = np.where((dense_tensor != 0) & (sparse_tensor == 0))

    X = np.zeros(np.insert(dim, 0, len(dim)))  # \boldsymbol{\mathcal{X}}
    T = np.zeros(np.insert(dim, 0, len(dim)))  # \boldsymbol{\mathcal{T}}
    Z = sparse_tensor.copy()
    last_tensor = sparse_tensor.copy()
    snorm = np.sqrt(np.sum(sparse_tensor ** 2))
    it = 0
    while True:
        current_rank=[]
        rho = min(rho * 1.05, 1e6) #good v=2
        #rho = min(rho * 1.1, 1e6)  # D4
        for k in range(len(dim)):
            current_rank.append(calculate_truncated_nuclear_norm(ten2mat(Z - T[k] / rho, k)))
            X[k] = mat2ten(svt_tnn(ten2mat(Z - T[k] / rho, k), alpha[k], rho, int(np.ceil(theta * dim[k]))), dim, k)
       # print(current_rank)
        def calculate_weights(numbers):
            # 计算每个数字的倒数
            reciprocals = [1 / x for x in numbers]

            # 计算倒数的总和
            sum_reciprocals = sum(reciprocals)

            # 计算归一化的权重
            weights = [r / sum_reciprocals for r in reciprocals]

            return weights
        if it>0:
            alpha=calculate_weights(current_rank)
            #print(alpha)
        Z[pos_missing] = np.mean(X + T / rho, axis=0)[pos_missing]
        T = T + rho * (X - np.broadcast_to(Z, np.insert(dim, 0, len(dim))))
        tensor_hat = np.einsum('k, kmnt -> mnt', alpha, X)
        tol = np.sqrt(np.sum((tensor_hat - last_tensor) ** 2)) / snorm
        last_tensor = tensor_hat.copy()
        it += 1
        if (it + 1) % 2 == 0:
            print('Iter: {}'.format(it + 1))
            print('RMSE: {:.6}'.format(compute_rmse(dense_tensor[pos_test], tensor_hat[pos_test])))
            print()
        if (tol < epsilon) or (it >= maxiter):
            break

    print('Imputation MAPE: {:.6}'.format(compute_mape(dense_tensor[pos_test], tensor_hat[pos_test])))
    print('Imputation RMSE: {:.6}'.format(compute_rmse(dense_tensor[pos_test], tensor_hat[pos_test])))
    print()

    return tensor_hat,pos_missing ,compute_mape(dense_tensor[pos_test], tensor_hat[pos_test]),compute_rmse(dense_tensor[pos_test], tensor_hat[pos_test])
import  dataLoader
import  time

missing_rate = 0.4
dense_tensor =dataLoader.load_traffic_data("PEMS04",view=1)

dim1, dim2, dim3 = dense_tensor.shape
np.random.seed(1000)
sparse_tensor = dense_tensor * np.round(np.random.rand(dim1, dim3) + 0.5 - missing_rate)[:, None, :]

start = time.time()
alpha = np.ones(3) / 3
rho = 1e-2
theta = 0.05
epsilon = 1e-2
maxiter = 100
myLRTC(dense_tensor, sparse_tensor, alpha, rho, theta, epsilon, maxiter)
end = time.time()
print('Running time: %d seconds' % (end - start))
print()