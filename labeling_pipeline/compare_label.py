import cv2
import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # 0 = all, 1 = INFO, 2 = WARNING, 3 = ERROR
import json
import argparse
import sys
sys.path.append("./sam3/sam3/")

import torch
import torchvision.ops as ops
from PIL import Image
from tqdm import tqdm
from scipy import ndimage
def find_correct_classes(mask, vltseg):
    '''
    Find the masks, than the next neighbour which is not white and use majority for class.
    Input: mask: Mask between VLTSeg and Sam3
           vltseg: Label of vltseg (ID Image)

    Output: New Label via nearest neighbor
    '''
    white_image = np.ones(np.shape(vltseg))*255
    x,y = np.where(mask[:,:,0]==255)
    for x_i,y_i in zip(x,y):

        if x_i != 0 and x_i !=479:
            if y_i !=0 and y_i != 767:
                i = 1
                stop = 1
                while stop != 0:
                    if i == 1:
                        neigbourgs = vltseg[x_i-i:x_i+i,y_i-i:y_i+i]
                    if i > 1:
                        if x_i-i < 0:
                            if y_i-i< 0:
                                neigbourgs = vltseg[x_i:x_i+i,y_i:y_i+i]
                            elif y_i+i > 767:
                                neigbourgs = vltseg[x_i:x_i+i, y_i-i:y_i]
                            else: 
                                neigbourgs = vltseg[x_i:x_i+i, y_i-i:y_i+i]
                        elif x_i+i > 479:
                            if y_i < 0:
                                neigbourgs = vltseg[x_i-i:x_i,y_i:y_i+i]
                            elif y_i+i > 767:
                                neigbourgs = vltseg[x_i-i:x_i, y_i:y_i+i]
                            else:
                                neigbourgs = vltseg[x_i-i:x_i,y_i-i:y_i+i]
                        else:
                            neigbourgs = vltseg[x_i-i:x_i+i,y_i-i:y_i+i]
                    values, indices = np.unique(neigbourgs, return_counts=True)
                    rm_mask = values != 255
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 25
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 33
                    indices = indices[rm_mask]
                    values = values[rm_mask]

                    if len(values) == 0:
                        i+=1
                    else:
                        stop = 0
            elif y_i==767:
                i = 1
                stop = 1
                while stop!=0:
                    if i==1:
                        neigbourgs = vltseg[x_i-i:x_i+i, y_i-i:y_i]
                    if i>1:
                        if x_i-i < 0:
                            if y_i-i< 0:
                                neigbourgs = vltseg[x_i:x_i+i, y_i]
                            else:
                                neigbourgs = vltseg[x_i:x_i+i, y_i-i:y_i]
                        elif x_i+i > 479:
                            if y_i-i<0:
                                neigbourgs = vltseg[x_i-i:x_i, y_i]
                            else:
                                neigbourgs = vltseg[x_i-i:x_i,y_i-i:y_i]
                        else:
                            
                            neigbourgs = vltseg[x_i-i:x_i+i, y_i-i:y_i]
                    values, indices = np.unique(neigbourgs, return_counts=True)
                    rm_mask = values != 255
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 25
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 33
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    if len(values) == 0:
                        i+=1
                    else:
                        stop = 0
            else:
                i = 1
                stop = 1
                while stop !=0:
                    if i==1:
                        neigbourgs = vltseg[x_i-i:x_i+i, y_i:y_i+i]
                    if i > 1:
                        if x_i-i< 0:
                            if y_i+i > 767:
                                neigbourgs = vltseg[x_i:x_i+i, y_i]
                            else:
                                neigbourgs = vltseg[x_i:x_i+i,y_i:y_i+i]
                        elif x_i+i> 479:
                            if y_i+i > 767:
                                neigbourgs = vltseg[x_i-i:x_i, y_i-i:y_i]
                            else:
                                neigbourgs = vltseg[x_i-i:x_i,y_i-i:y_i+i]
                        else:
                            
                            neigbourgs = vltseg[x_i-i:x_i+i, y_i:y_i+i]
                    values, indices = np.unique(neigbourgs, return_counts=True)
                    rm_mask = values != 255
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 25
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 33
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    if len(values) == 0:
                        i+=1
                    else:
                        stop = 0
        elif x_i==479:
            if y_i!=0 and y_i != 767:
                i = 1
                stop = 1
                while stop !=0:
                    if i == 1:
                        neigbourgs = vltseg[x_i-i:x_i, y_i-i:y_i+i]
                    if i> 1:
                        if y_i-i<0:
                            neigbourgs = vltseg[x_i-i:x_i,y_i:y_i+i]
                        elif y_i+i>767:
                            neigbourgs = vltseg[x_i-i:x_i,y_i-i:y_i]
                        else:
                            neigbourgs = vltseg[x_i-i:x_i,y_i-i:y_i+i]
                        
                    
                    values, indices = np.unique(neigbourgs, return_counts=True)
                    rm_mask = values != 255
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 25
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 33
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    if len(values) == 0:
                        i+=1
                    else:
                        stop = 0
            elif y_i == 767:
                i = 1
                stop = 1
                while stop !=0:

                    neigbourgs = vltseg[x_i-i:x_i, y_i-i:y_i]
                        
                    
                    values, indices = np.unique(neigbourgs, return_counts=True)
                    rm_mask = values != 255
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 25
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 33
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    if len(values) == 0:
                        i+=1
                    else:
                        stop = 0
            else:
                i = 1
                stop =1
                while stop !=0:
                    neigbourgs = vltseg[x_i-i:x_i, y_i:y_i+i]
                    
                    values, indices = np.unique(neigbourgs, return_counts=True)
                    rm_mask = values != 255
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 25
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 33
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    if len(values) == 0:
                        i+=1
                    else:
                        stop = 0
        else:  #x = 0
            if y_i !=0 and y_i !=767:
                i = 1
                stop =1
                while stop !=0:
                    if i == 1:
                        neigbourgs = vltseg[x_i:x_i+i, y_i-i:y_i+i]
                    if i>1:
                        if y_i-i < 0:
                            neigbourgs = vltseg[x_i:x_i+i,y_i:y_i+i]
                        elif y_i+i > 767:
                            neigbourgs = vltseg[x_i:x_i+i,y_i-i:y_i]
                        else:
                            neigbourgs = vltseg[x_i:x_i+i, y_i-i:y_i+i]

                    values, indices = np.unique(neigbourgs, return_counts=True)
                    rm_mask = values != 255
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 25
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 33
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    if len(values) == 0:
                        i+=1
                    else:
                        stop = 0
            elif y_i==767:
                i = 1
                stop =1
                while stop !=0:
                    neigbourgs = vltseg[x_i:x_i+1, y_i-1:y_i]
                    
                    values, indices = np.unique(neigbourgs, return_counts=True)
                    rm_mask = values != 255
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 25
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 33
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    if len(values) == 0:
                        i+=1
                    else:
                        stop = 0
            else:
                i = 1
                stop = 1
                while stop != 0:
                    neigbourgs = vltseg[x_i:x_i+1, y_i:y_i+1]
                    
                    values, indices = np.unique(neigbourgs, return_counts=True)
                    rm_mask = values != 255
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 25
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    rm_mask = values != 33
                    indices = indices[rm_mask]
                    values = values[rm_mask]
                    if len(values) == 0:
                        i+=1
                    else:
                        stop = 0
            
        idx = np.argmax(indices)
        white_image[x_i,y_i] = values[idx]
    masks = white_image != 255
    vltseg[masks] = white_image[masks]
    return vltseg


def extract_vlts_mask(v_img,color):
    img_arr=np.array(v_img)
    r, g, b = img_arr[:, :, 0], img_arr[:, :, 1], img_arr[:, :, 2]
    c_r,c_g,c_b=color[0],color[1],color[2]
    mask=((r==c_r)&(g==c_g)&(b==c_b))
    return mask

def draw_binary_mask(image, mask,color):
    mask = mask.astype(bool)
    # overlay = image.copy()
    if color==(0,0,0):
        output=np.ones((image.shape[0], image.shape[1]), dtype=np.uint8)*255
        output[mask]=0
    else:
        output=np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        output[mask]=255
    # overlay=image
    # overlay[mask] = (np.array(color) + image[mask]).astype(np.uint8)
    return output


def compute_differences(inst, vlts, comp_path, instance_ids, classes_ids):
    inst_mask = np.zeros(np.shape(inst), dtype=np.uint8)
    class_mask = np.ones(np.shape(inst), dtype=np.uint8)*255
    for id in instance_ids:
        inst_mask[inst == id] = 255
    cv2.imwrite('inst.png', inst)
    cv2.imwrite('mask.png', inst_mask)
    for id in classes_ids:
        class_mask[vlts == id] = 0
    cv2.imwrite('class_mask.png', class_mask)
    cv2.imwrite('class.png', vlts)
    compared_img = cv2.bitwise_and(cv2.bitwise_not(class_mask), cv2.bitwise_not(inst_mask))
    cv2.imwrite(comp_path, compared_img)
    

instance_path = 'path/to/instances'
label_path = 'path/to/sam3_labels'
comp_save_path = 'path/to/mask'
instance_ids = [1,2]
class_ids = [35,35]
save_comb_labels = 'path/to/save/new_sam3_labels'

#-----------------------------------------------------Masking-----------------------------------------#

# os.makedirs(comp_save_path, exist_ok = True)
# for root, dirs, files in os.walk(instance_path):
#    for file in files:
#        if file.endswith('.png'):
#            inst = cv2.imread(os.path.join(instance_path,file))[:,:,0]
#            vlts = cv2.imread(os.path.join(label_path,file))[:,:,0]
#            comp_path = os.path.join(comp_save_path,file)
#            compute_differences(inst, vlts, comp_path, instance_ids, class_ids)



#-------------------------------------------------------------------------------------------------------#



# #For whole masks
# for root, dirs, files in os.walk(label_path):
#     for file in files:
#         if file.endswith('.png'):

#             print(file)

#             labels = cv2.imread(
#                 os.path.join(label_path, file),
#                 cv2.IMREAD_GRAYSCALE
#             )

#             fill_mask = cv2.imread(
#                 os.path.join(comp_save_path, file),
#                 cv2.IMREAD_GRAYSCALE
#             )

#             missing_pixels = fill_mask == 255

#             _, indices = ndimage.distance_transform_edt(
#                 missing_pixels,
#                 return_indices=True
#             )

#             filled_labels = labels[indices[0], indices[1]]

#             cv2.imwrite(
#                 os.path.join(save_comb_labels, file),
#                 filled_labels
#             )

# For boundarys

exclude_ids = [255, 35]   # Excluding classes

os.makedirs(save_comb_labels, exist_ok=True)

for root, dirs, files in os.walk(label_path):
    for file in files:
        if file.endswith('.png'):

            print(file)

            labels = cv2.imread(
                os.path.join(label_path, file),
                cv2.IMREAD_GRAYSCALE
            )

            fill_mask = cv2.imread(
                os.path.join(comp_save_path, file),
                cv2.IMREAD_GRAYSCALE
            )

            missing_pixels = fill_mask == 255

            valid_source = np.ones_like(labels, dtype=bool)

            for exclude_id in exclude_ids:
                valid_source &= labels != exclude_id

            invalid_pixels = missing_pixels | (~valid_source)

            _, indices = ndimage.distance_transform_edt(
                invalid_pixels,
                return_indices=True
            )

            filled_labels = labels.copy()

            filled_labels[missing_pixels] = labels[
                indices[0][missing_pixels],
                indices[1][missing_pixels]
            ]

            cv2.imwrite(
                os.path.join(save_comb_labels, file),
                filled_labels
            )