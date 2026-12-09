import numpy as np
import cv2
import os
path_in = 'path/to/instance'
path_mask = 'path/to/mask'
mask_ids = [2]
os.makedirs(path_mask, exist_ok=True)
for root, dir, files in os.walk(path_in):
    for i, file in enumerate(sorted(files)):

        image = cv2.imread(os.path.join(root,file), cv2.IMREAD_GRAYSCALE)
        mask = np.zeros(np.shape(image))
        black = np.zeros(np.shape(image))
        for id in mask_ids:
            mask[image==id] = 255

        cv2.imwrite(os.path.join(path_mask, file), mask)