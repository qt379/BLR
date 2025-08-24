import numpy as np
import  dataLoader
import  numpy as np
import  evaluation

def low_rank_approximation(data, num_singular_values=5):
    U, s, Vt = np.linalg.svd(data, full_matrices=False)
    s[num_singular_values:] = 0
    #print(s)
    S = np.diag(s)
    approx_data = U @ S @ Vt
    return approx_data


def find_strong_low_rank_rows(original_data, approx_data, percent=30):

    row_std = np.std(original_data - approx_data, axis=1)
    row_std = np.mean((original_data - approx_data) ** 2, axis=1)
    num_rows = int(len(row_std) * percent / 100)

    # Select indices with the lowest standard deviation
    strong_low_rank_indices = np.argsort(row_std)[:num_rows]

    return strong_low_rank_indices


# Reshape and find weak low rank rows
def process_data(data, shape,percent=30):
    reshaped_data = data.reshape(shape)
    #print(reshaped_data.shape)
    approx_data = low_rank_approximation(reshaped_data)
    strong_rows = find_strong_low_rank_rows(reshaped_data, approx_data,percent=percent)
    #print(strong_rows)
    # Create a mask for the weak low rank positions
    mask = np.zeros_like(reshaped_data, dtype=bool)
    mask[strong_rows, :] = True
    return mask.reshape(data.shape)

def fill_data_time(gt, missing_pos):
    filled_data = np.copy(gt)
    n_locations, n_samples = gt.shape
    print("n_location",n_locations)
    print("n_samples", n_samples)
    for location in range(n_locations):
        times = np.arange(n_samples)
        known_data = gt[location, missing_pos[location] == 1]
        known_times = times[missing_pos[location] == 1]

        if known_data.size > 1:  # Ensure there's at least two points to interpolate between
            filled_data[location, :] = np.interp(times, known_times, known_data)

    return filled_data
