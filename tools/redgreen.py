import os
from pathlib import Path

import numpy as np
import cv2
import matplotlib.pyplot as plt


def get_img_name_list(path):
    """
    获取文件列表
    """
    return os.listdir(path)


def create_save_dir(path):
    """
    创建保存目录
    """
    if not os.path.exists(path):
        os.makedirs(path)


# Function to generate red-green comparison map
def generate_red_green_map(pred, gt, save_path):
    """
    Generate a red-green map comparing the prediction and ground truth.
    Green: Correct prediction
    Red: Incorrect prediction
    """
    # Squeeze to ensure pred and gt are 2D arrays (height, width)
    pred = np.squeeze(pred)
    gt = np.squeeze(gt)

    # Check if both pred and gt have the same shape
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred shape {pred.shape}, gt shape {gt.shape}")

    # Create an empty 3-channel image (for RGB visualization)
    height, width = pred.shape
    red_green_image = np.zeros((height, width, 3), dtype=np.uint8)

    # Define the conditions for different pixel categories
    index_tp = np.where(np.logical_and(pred == 1, gt == 1))  # True Positive
    index_fp = np.where(np.logical_and(pred == 1, gt == 0))  # False Positive
    index_tn = np.where(np.logical_and(pred == 0, gt == 0))  # True Negative
    index_fn = np.where(np.logical_and(pred == 0, gt == 1))  # False Negative

    # Assign colors to the corresponding pixels
    red_green_image[index_tp] = [255, 255, 255]  # white for true positive
    red_green_image[index_fp] = [255, 0, 0]  # red for false positive
    red_green_image[index_tn] = [0, 0, 0]  # black for true negative
    red_green_image[index_fn] = [0, 255, 255]  # Cyan for false negative

    # Save the image
    plt.imsave(save_path, red_green_image)


def make_rg_imgs(pred_path, gt_path, save_path, thr=128):
    label_names = get_img_name_list(gt_path)
    result_names = get_img_name_list(pred_path)

    # 创建保存目录
    create_save_dir(save_path)

    for label_name in label_names:
        tag = label_name.split('.jpg')[0]
        result_name = next((x for x in result_names if tag in x), None)

        if result_name is None:
            print(f"Warning: No matching result for {label_name}. Skipping...")
            continue

        # Load label and prediction images (ensure grayscale)
        label_file = os.path.join(gt_path, label_name)
        result_file = os.path.join(pred_path, result_name)

        label_img = cv2.imread(label_file, cv2.IMREAD_GRAYSCALE)
        result_img = cv2.imread(result_file, cv2.IMREAD_GRAYSCALE)

        if label_img is None or result_img is None:
            print(f"Error: Could not read files {label_file} or {result_file}.")
            continue

        # Thresholding
        pred_np = (result_img > thr).astype(np.uint8)
        gt_np = (label_img > thr).astype(np.uint8)

        # Create the save path for the red-green comparison map
        save_file = os.path.join(save_path, result_name)

        # Generate and save the red-green comparison map
        generate_red_green_map(pred_np, gt_np, save_file)


def generate_red_green_map(args, img_list):
    # 创建 numpy 数据格式
    dtype = np.dtype([
    ('img_name', 'U50'),
    ('f1', float),
    ('pred', np.float32, (1, 256, 256)),
    ('label', np.int64, (1, 256, 256))])

    vis_imgs = np.empty(len(img_list), dtype=dtype)
    data_tuples = []

    # 创建元素为(img_name, f1)的数据列表
    for d in img_list:
        # 提取图片名
        img_name = d['img_name']
        # 提取F1分数
        f1 = d['f1']
        pred = d['pred']
        label = d['label']
        data_tuples.append((img_name, f1, pred, label))

    # 排序之后的结果
    vis_imgs = np.array(data_tuples, dtype=dtype)
    vis_imgs = vis_imgs[vis_imgs['f1'].argsort()[::-1]]
    for i in range(len(vis_imgs)):
        mask = vis_imgs[i]['pred'].squeeze(0)
        label = vis_imgs[i]['label'].squeeze(0)
        file_name = f"{str(i).zfill(4)}_{vis_imgs[i]['img_name']}"
        cv2.imwrite(
            str(Path(args.pred_path) / file_name),
            (mask * 255).astype(np.uint8)
        )
        cv2.imwrite(
            str(Path(args.gt_path) / 'label' / file_name),
            (label * 255).astype(np.uint8)
        )
    make_rg_imgs(args.pred_path, args.gt_path, args.rg_path)
