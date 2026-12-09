import numpy as np
import cv2
import os

path = 'path/to/sam3_labels'
save_path = 'path/to/save/expanded_mask'
masks = 'path/to/mask'      #This is the mask of the OOD objects

expand_pixels = 5
os.makedirs(save_path, exist_ok=True)

kernel_size = 2*expand_pixels +1
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))  #Or MORPH_RECT for rectangle expansion
id_list = [22]
for root, dir, files in os.walk(masks):
    for file in files:
        mask = cv2.imread(os.path.join(root,file), cv2.IMREAD_GRAYSCALE)
        image = cv2.imread(os.path.join(path,file), cv2.IMREAD_GRAYSCALE)
        expanded_mask = cv2.dilate(mask, kernel, iterations = 1)
        black_mask = np.zeros(np.shape(image))
        for id in id_list:
            if id in image[expanded_mask==255]:
                black_mask[(expanded_mask==255) & (image == id)] = 255
        cv2.imwrite(os.path.join(save_path, file), black_mask)

