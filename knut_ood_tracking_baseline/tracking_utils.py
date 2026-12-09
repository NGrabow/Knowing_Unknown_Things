import os
import cv2
import time
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from skimage import measure as ms
'''
Code is adapted from https://github.com/kmaag/OOD-Tracking/
'''


def nearest_neighbour(comp_n, eps_near):

    for j1 in np.unique(comp_n)[1:]:
        tmp_j1 = np.zeros(comp_n.shape)
        tmp_j1[comp_n == j1] = 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (int(eps_near*2)+1, int(eps_near*2)+1))
        dilation = cv2.dilate(tmp_j1, kernel, iterations=1)

        for j2 in np.unique(comp_n)[1:]:
            if j1 != j2 and np.sum(comp_n[dilation == 1] == j2) > 0:
                comp_n[comp_n == j2] = j1

    return comp_n


def shift(i, imx, imy, time_series_components, comp_n, percentage, epsilon):

    comp_n_1_tmp = time_series_components[1].copy()
    x_y_indices = np.sum(np.asarray(np.where(comp_n_1_tmp == i)), axis=1)
    mean_x_n_1 = x_y_indices[1] / np.sum(comp_n_1_tmp == i)
    mean_y_n_1 = x_y_indices[0] / np.sum(comp_n_1_tmp == i)

    comp_n_2_tmp = time_series_components[2].copy()
    x_y_indices = np.sum(np.asarray(np.where(comp_n_2_tmp == i)), axis=1)
    mean_x_n_2 = x_y_indices[1] / np.sum(comp_n_2_tmp == i)
    mean_y_n_2 = x_y_indices[0] / np.sum(comp_n_2_tmp == i)

    # print("shift overlap")

    x_shift = int(mean_x_n_1 - mean_x_n_2)
    y_shift = int(mean_y_n_1 - mean_y_n_2)

    shifted_comp = np.zeros((imx, imy))
    shifted_comp[comp_n_1_tmp == i] = 1
    if x_shift < 0:
        shifted_comp = np.concatenate(
            (np.zeros((-x_shift, imy)), shifted_comp), axis=0)
        shifted_comp = shifted_comp[:imx, :]
    elif x_shift > 0:
        shifted_comp = np.concatenate(
            (shifted_comp, np.zeros((x_shift, imy))), axis=0)
        shifted_comp = shifted_comp[x_shift:, :]
    if y_shift < 0:
        shifted_comp = np.concatenate(
            (np.zeros((imx, -y_shift)), shifted_comp), axis=1)
        shifted_comp = shifted_comp[:, :imy]
    elif y_shift > 0:
        shifted_comp = np.concatenate(
            (shifted_comp, np.zeros((imx, y_shift))), axis=1)
        shifted_comp = shifted_comp[:, y_shift:]

    max_iou = 0
    max_index = 0

    for j in np.unique(comp_n)[1:]:

        intersection = np.sum(np.logical_and(shifted_comp == 1, comp_n == j))
        union = np.sum(np.logical_or(shifted_comp == 1, comp_n == j))

        if union > 0:
            if (intersection / union) >= percentage:
                time_series_components[0, comp_n == j] = i
                comp_n[comp_n == j] = 0

            if (intersection / union) > max_iou:
                max_iou = (intersection / union)
                max_index = j

    if max_iou > 0:
        time_series_components[0, comp_n == max_index] = i
        comp_n[comp_n == max_index] = 0

    else:

        min_distance = 2000
        min_index = 0

        dir_n_2_n_1_x = mean_x_n_1 - mean_x_n_2
        dir_n_2_n_1_y = mean_y_n_1 - mean_y_n_2

        for j in np.unique(comp_n)[1:]:

            comp_n_tmp = comp_n.copy()
            x_y_indices = np.sum(np.asarray(np.where(comp_n_tmp == j)), axis=1)
            mean_x_n = x_y_indices[1] / np.sum(comp_n_tmp == j)
            mean_y_n = x_y_indices[0] / np.sum(comp_n_tmp == j)

            dir_n_1_n_x = mean_x_n - mean_x_n_1
            dir_n_1_n_y = mean_y_n - mean_y_n_1

            dist = (dir_n_1_n_x**2 + dir_n_1_n_y**2) ** 0.5 + ((dir_n_2_n_1_x -
                                                                dir_n_1_n_x)**2 + (dir_n_2_n_1_y - dir_n_1_n_y)**2)**0.5
            if dist < min_distance:
                min_distance = dist
                min_index = j

        if min_index > 0 and min_distance <= epsilon:
            time_series_components[0, comp_n == min_index] = i
            comp_n[comp_n == min_index] = 0

    return time_series_components, comp_n


def shift_simplified(i, time_series_components, comp_n, epsilon):

    min_distance = 2000
    min_index = 0

    comp_n_1_tmp = time_series_components[1].copy()
    x_y_indices = np.sum(np.asarray(np.where(comp_n_1_tmp == i)), axis=1)
    mean_x_n_1 = x_y_indices[1] / np.sum(comp_n_1_tmp == i)
    mean_y_n_1 = x_y_indices[0] / np.sum(comp_n_1_tmp == i)

    for j in np.unique(comp_n)[1:]:

        comp_n_tmp = comp_n.copy()
        x_y_indices = np.sum(np.asarray(np.where(comp_n_tmp == j)), axis=1)
        mean_x_n = x_y_indices[1] / np.sum(comp_n_tmp == j)
        mean_y_n = x_y_indices[0] / np.sum(comp_n_tmp == j)

        dist = ((mean_x_n - mean_x_n_1)**2 + (mean_y_n - mean_y_n_1)**2)**0.5
        if dist < min_distance:
            min_distance = dist
            min_index = j

    if min_index > 0 and min_distance <= epsilon:
        time_series_components[0, comp_n == min_index] = i
        comp_n[comp_n == min_index] = 0

    return time_series_components, comp_n


def overlap(i, time_series_components, comp_n, percentage):

    max_iou = 0
    max_index = 0

    for j in np.unique(comp_n)[1:]:

        intersection = np.sum(np.logical_and(time_series_components[1] == i, comp_n == j))
        union = np.sum(np.logical_or(time_series_components[1] == i, comp_n == j))

        if union > 0:
            if (intersection / union) >= percentage:
                time_series_components[0, comp_n == j] = i
                comp_n[comp_n == j] = 0

            if (intersection / union) > max_iou:
                max_iou = (intersection / union)
                max_index = j

    if max_iou > 0:
        time_series_components[0, comp_n == max_index] = i
        comp_n[comp_n == max_index] = 0

    return time_series_components, comp_n


def regression(i, imx, imy, time_series_components, comp_n, eps_time, percentage, reg_steps):

    comp_n_all_tmp = time_series_components[1:].copy()

    mean_x_list = []
    mean_y_list = []
    mean_t_list = []
    max_counter_mean_idx = np.zeros((4))

    for c in range(reg_steps):
        idx = reg_steps-1-c
        if np.sum(comp_n_all_tmp[idx] == i) > 0:
            x_y_indices = np.sum(np.asarray(
                np.where(comp_n_all_tmp[idx] == i)), axis=1)
            mean_x_list.append(
                x_y_indices[1] / np.sum(comp_n_all_tmp[idx] == i))
            mean_y_list.append(
                x_y_indices[0] / np.sum(comp_n_all_tmp[idx] == i))
            mean_t_list.append(c)
            if np.sum(comp_n_all_tmp[idx] == i) > max_counter_mean_idx[0]:
                max_counter_mean_idx[0] = np.sum(comp_n_all_tmp[idx] == i)
                max_counter_mean_idx[1] = mean_x_list[-1]
                max_counter_mean_idx[2] = mean_y_list[-1]
                max_counter_mean_idx[3] = idx

    if len(mean_t_list) >= 2:
        # linear regression of geometric centers
        b_x, a_x, _, _, _ = linregress(mean_t_list, mean_x_list)
        b_y, a_y, _, _, _ = linregress(mean_t_list, mean_y_list)
        pred_x = a_x + b_x * reg_steps
        pred_y = a_y + b_y * reg_steps

        min_distance = 2000
        min_index = 0

        for j in np.unique(comp_n)[1:]:

            comp_n_tmp = comp_n.copy()
            x_y_indices = np.sum(np.asarray(np.where(comp_n_tmp == j)), axis=1)
            mean_x_n = x_y_indices[1] / np.sum(comp_n_tmp == j)
            mean_y_n = x_y_indices[0] / np.sum(comp_n_tmp == j)

            dist = ((mean_x_n - pred_x)**2 + (mean_y_n - pred_y)**2)**0.5
            if dist < min_distance:
                min_distance = dist
                min_index = j

        if min_index > 0 and min_distance <= eps_time:
            time_series_components[0, comp_n == min_index] = i
            comp_n[comp_n == min_index] = 0

        else:

            x_shift = int(pred_x - max_counter_mean_idx[1])
            y_shift = int(pred_y - max_counter_mean_idx[2])

            shifted_comp = np.zeros((imx, imy))
            shifted_comp[comp_n_all_tmp[int(max_counter_mean_idx[3])] == i] = 1
            if x_shift < 0:
                shifted_comp = np.concatenate(
                    (np.zeros((-x_shift, imy)), shifted_comp), axis=0)
                shifted_comp = shifted_comp[:imx, :]
            elif x_shift > 0:
                shifted_comp = np.concatenate(
                    (shifted_comp, np.zeros((x_shift, imy))), axis=0)
                shifted_comp = shifted_comp[x_shift:, :]
            if y_shift < 0:
                shifted_comp = np.concatenate(
                    (np.zeros((imx, -y_shift)), shifted_comp), axis=1)
                shifted_comp = shifted_comp[:, :imy]
            elif y_shift > 0:
                shifted_comp = np.concatenate(
                    (shifted_comp, np.zeros((imx, y_shift))), axis=1)
                shifted_comp = shifted_comp[:, y_shift:]

            max_iou = 0
            max_index = 0

            for j in np.unique(comp_n)[1:]:

                intersection = np.sum(np.logical_and(
                    shifted_comp == 1, comp_n == j))
                union = np.sum(np.logical_or(shifted_comp == 1, comp_n == j))

                if union > 0:
                    if (intersection / union) >= percentage:
                        time_series_components[0, comp_n == j] = i
                        comp_n[comp_n == j] = 0

                    if (intersection / union) > max_iou:
                        max_iou = (intersection / union)
                        max_index = j

            if max_iou > 0:
                time_series_components[0, comp_n == max_index] = i
                comp_n[comp_n == max_index] = 0

    return time_series_components, comp_n


def segments_tracking_i(base_path, folder_name, save_path, flag_plot=False): 


    folder_path = os.path.join(save_path, folder_name)
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    epsilon = 50  
    num_reg = 5
    eps_near = epsilon/5  
    eps_time = epsilon 
    percentage = 0.35
    
    max_seg_num = 0

    for n, file_name in enumerate(sorted(os.listdir(os.path.join(base_path, folder_name)))):

        start = time.time()

        if os.path.isfile(os.path.join(folder_path, file_name)):
            comp = np.load(os.path.join(folder_path, file_name))
            max_seg_num = max(max_seg_num, comp.max())
        else:

            comp_n = np.load(os.path.join(base_path, folder_name, file_name))
            comp_n = ms.label(comp_n, background=0)

            imx = comp_n.shape[0]
            imy = comp_n.shape[1]

            time_series_components = np.zeros((num_reg+1, imx, imy))
            for m in range(1, num_reg+1):
                if n >= m:
                    time_series_components[m] = np.load(os.path.join(folder_path, f"rgb_{n-m:06d}.npy")) 

            comp_n = nearest_neighbour(comp_n, eps_near)

            if n == 0:
                time_series_components[0] = comp_n.copy()

            else:
                comp_pixel_counter = np.zeros((int(max_seg_num)+1))
                comp_n_1_tmp = time_series_components[1].copy()
                val, counts = np.unique(np.asarray(comp_n_1_tmp, dtype='int64'), return_counts=True)
                comp_pixel_counter[val] = counts
                idx_field_n_1 = np.argsort(-1*comp_pixel_counter)

                for i in idx_field_n_1:
                    if i != 0 and np.sum(time_series_components[1] == i) > 0:
                        if np.sum(time_series_components[2] == i) > 0:
                            time_series_components, comp_n = shift(i, imx, imy, time_series_components, comp_n, percentage, epsilon)
                        else:
                            time_series_components, comp_n = shift_simplified(
                                i, time_series_components, comp_n, epsilon)

                for i in idx_field_n_1:
                    if i != 0 and np.sum(time_series_components[1] == i) > 0:
                        time_series_components, comp_n = overlap(
                            i, time_series_components, comp_n, percentage)

                if n >= 3:
                    reg_steps = min(n, num_reg)
                    for i in range(1, int(max_seg_num)+1):
                        if np.sum(time_series_components[0] == i) == 0 and np.sum(time_series_components[1:] == i) > 0:
                            time_series_components, comp_n = regression(
                                i, imx, imy, time_series_components, comp_n, eps_time, percentage, reg_steps)

                for j in np.unique(comp_n)[1:]:
                    max_seg_num += 1
                    # print("new number: number, index j", max_seg_num, j)
                    time_series_components[0, comp_n == j] = max_seg_num

            max_seg_num = max(max_seg_num, time_series_components[0].max())
            np.save(os.path.join(folder_path, file_name), time_series_components[0])

            if flag_plot:
                plot_components(time_series_components[0], os.path.join(folder_path, file_name.replace('.npy','.png')))



rng = np.random.default_rng(42)
colors = rng.random((5000, 3))
colors[0] = [0, 0, 0]

def plot_components(comp_n, save_path_img=None):

    comp_n = comp_n.astype(np.int32)
    colored = colors[comp_n]

    plt.figure(figsize=(8, 6))
    plt.imshow(colored)
    plt.axis("off")
    #print(save_path_img)
    if save_path_img:
        plt.savefig(save_path_img, dpi=300, bbox_inches="tight", pad_inches=0)

    # plt.show()
    plt.close()



