import os
import cv2
import pickle
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path
import tqdm
from tracking_utils import segments_tracking_i
'''
Code adapted from https://github.com/kmaag/OOD-Tracking/
'''

def main():

    # Generate OoD binary mask for tracking
    # base_path = r"path/to/uncertainty/values"
    # save_path = r"path/to/save/uncertainty/values"
    # plot_path = os.path.join(save_path, "plots")
    # os.makedirs(plot_path, exist_ok=True)

    # for folder_name in os.listdir(base_path):
    #     folder_path = os.path.join(base_path, folder_name)
    #     os.makedirs(os.path.join(save_path, folder_name), exist_ok=True)

    #     for file_name in os.listdir(folder_path):

    #         data = np.load(os.path.join(folder_path, file_name))
    #         data_thresholded = (data >= 0.942).astype(np.uint8)

    #         np.save(os.path.join(save_path, folder_name, file_name), data_thresholded)

            # plt.figure(figsize=(8, 6))
            # plt.imshow(data_thresholded, cmap="gray")
            # plt.axis("off")
            # plt.title(file_name)

            # plot_file = os.path.join(
            #     plot_path,
            #     folder_name + '_' +
            #     os.path.splitext(file_name)[0] + ".png"
            # )

            # plt.savefig(
            #     plot_file,
            #     dpi=200,
            #     bbox_inches="tight",
            #     pad_inches=0
            # )
            # plt.close()



    # tracking
    test_val = ['val']#,'test']
    method = [ 'entropy_max']
    for tv in test_val:
        for meth in method:
            base_path = f"path/to/save/uncertainty/{meth}_binmask"
            save_path = f"path/to/save/tracking/tracking_{meth}"

            for folder_name in tqdm.tqdm(os.listdir(base_path)):
                segments_tracking_i(base_path, folder_name, save_path, False)


if __name__ == "__main__":
    main()