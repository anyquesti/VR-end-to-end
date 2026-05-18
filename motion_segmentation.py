# -*- coding: utf-8 -*-
"""
动静分离
"""

import os
import sys
import cv2
import torch
import importlib.util
import numpy as np
from tqdm import tqdm


# ============================================================
# 路径配置区
# ============================================================
# 请替换成你原来代码中的路径值，变量名不要改

SAM2_PATH = "sam2"
SAM2_CHECKPOINT = os.path.join(SAM2_PATH, "checkpoints", "sam2.1_hiera_large.pt")
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"

OUTPUT_DIR = "output_"
STATIC_IMAGES_DIR = "static_images_"
DYNAMIC_IMAGES_DIR = "dynamic_images_"
MASKS_DIR = "masks_"
VIS_DEBUG_DIR = "vis_debug_"


# ============================================================
# 处理帧数参数
# ============================================================

MAX_FRAMES = 300


# ============================================================
# SAM2 动态导入
# ============================================================

def import_sam2_modules():
    build_sam_path = os.path.join(SAM2_PATH, "sam2", "build_sam.py")
    predictor_path = os.path.join(SAM2_PATH, "sam2", "sam2_image_predictor.py")

    if not os.path.exists(build_sam_path):
        raise FileNotFoundError(f"未找到 build_sam.py: {build_sam_path}")

    if not os.path.exists(predictor_path):
        raise FileNotFoundError(f"未找到 sam2_image_predictor.py: {predictor_path}")

    if SAM2_PATH not in sys.path:
        sys.path.insert(0, SAM2_PATH)

    spec1 = importlib.util.spec_from_file_location("build_sam", build_sam_path)
    build_sam_module = importlib.util.module_from_spec(spec1)
    spec1.loader.exec_module(build_sam_module)
    build_sam2 = build_sam_module.build_sam2

    spec2 = importlib.util.spec_from_file_location("sam2_image_predictor", predictor_path)
    predictor_module = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(predictor_module)
    SAM2ImagePredictor = predictor_module.SAM2ImagePredictor

    return build_sam2, SAM2ImagePredictor


build_sam2, SAM2ImagePredictor = import_sam2_modules()


# ============================================================
# 参数区
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 人物运动检测
FLOW_THRESHOLD = 4.8
FRAME_DIFF_THRESHOLD = 12
MIN_MOTION_AREA = 12

# 主体聚合
MAIN_SUBJECT_MIN_AREA = 120
MERGE_KERNEL_SIZE = 35
MOTION_DILATE_KERNEL = 21

# 人物 bbox 扩张
BOX_EXPAND_X_RATIO = 0.28
BOX_EXPAND_Y_RATIO = 0.32
BOX_MIN_PAD = 30

# SAM mask 面积限制
MIN_MASK_RATIO = 0.0002
MAX_MASK_RATIO_NORMAL = 0.35
MAX_MASK_RATIO_MAIN = 0.60
MAX_MASK_RATIO_OBJECT = 0.18

# 后处理
FINAL_OPEN_KERNEL = 3
FINAL_CLOSE_KERNEL = 9

# 手持杯/壶增强
HAND_OBJECT_ROI_PAD_X = 180
HAND_OBJECT_ROI_PAD_Y = 160
HAND_OBJECT_MIN_AREA = 20
HAND_OBJECT_MAX_AREA_RATIO = 0.08
HAND_OBJECT_PERSON_DILATE = 35

# 高脚杯增强
GLASS_ROI_PAD_X = 220
GLASS_ROI_PAD_Y_UP = 120
GLASS_ROI_PAD_Y_DOWN = 220
GLASS_MIN_AREA = 15
GLASS_MAX_AREA_RATIO = 0.08

# 液体流增强
LIQUID_MIN_AREA = 3
LIQUID_MAX_AREA_RATIO = 0.02
LIQUID_LINE_WIDTH = 80
LIQUID_DIFF_THRESHOLD = 8
LIQUID_BRIGHT_THRESHOLD = 35

SAVE_DEBUG = True


# ============================================================
# 工具函数
# ============================================================

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def read_image(path):
    return cv2.imread(path, cv2.IMREAD_COLOR)


def clamp_point(x, y, w, h):
    return int(max(0, min(w - 1, x))), int(max(0, min(h - 1, y)))


def clamp_box(x1, y1, x2, y2, w, h):
    x1 = int(max(0, min(w - 1, x1)))
    y1 = int(max(0, min(h - 1, y1)))
    x2 = int(max(0, min(w - 1, x2)))
    y2 = int(max(0, min(h - 1, y2)))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def box_to_mask(box, shape):
    h, w = shape[:2]
    x1, y1, x2, y2 = clamp_box(box[0], box[1], box[2], box[3], w, h)
    mask = np.zeros((h, w), dtype=bool)
    mask[y1:y2 + 1, x1:x2 + 1] = True
    return mask


def mask_bbox(mask_bool, pad=0, image_shape=None):
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return None

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    x1 -= pad
    x2 += pad
    y1 -= pad
    y2 += pad

    if image_shape is not None:
        h, w = image_shape[:2]
        x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, w, h)

    return [int(x1), int(y1), int(x2), int(y2)]


def to_gray_enhanced(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray


def remove_tiny_components(mask_uint8, min_area):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
    clean = np.zeros_like(mask_uint8)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            clean[labels == i] = 255

    return clean


def fill_holes(mask_uint8):
    if mask_uint8.dtype != np.uint8:
        mask_uint8 = mask_uint8.astype(np.uint8)

    h, w = mask_uint8.shape
    flood = mask_uint8.copy()
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    flood_inv = cv2.bitwise_not(flood)
    filled = cv2.bitwise_or(mask_uint8, flood_inv)
    return filled


def get_inside_points_from_mask(mask_bool, max_points=8, min_radius=10):
    mask_uint8 = (mask_bool.astype(np.uint8)) * 255
    if mask_uint8.sum() == 0:
        return []

    dist = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)
    temp = dist.copy()
    points = []

    for _ in range(max_points):
        _, max_val, _, max_loc = cv2.minMaxLoc(temp)
        if max_val <= 0:
            break

        px, py = max_loc
        points.append((px, py))

        radius = max(min_radius, int(max_val * 2.0))
        cv2.circle(temp, (px, py), radius, 0, -1)

    return points


def keep_component_with_max_overlap(mask_bool, ref_bool):
    mask_uint8 = mask_bool.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)

    if num_labels <= 1:
        return mask_bool

    best_idx = -1
    best_overlap = -1

    for i in range(1, num_labels):
        comp = (labels == i)
        overlap = np.logical_and(comp, ref_bool).sum()
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = i

    if best_idx < 0:
        return mask_bool

    return labels == best_idx


def keep_components_by_area(mask_bool, min_area, max_area=None):
    mask_uint8 = mask_bool.astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
    out = np.zeros_like(mask_bool, dtype=bool)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        if max_area is not None and area > max_area:
            continue
        out[labels == i] = True

    return out


def union_masks(*masks):
    if not masks:
        return None
    out = np.zeros_like(masks[0], dtype=bool)
    for m in masks:
        if m is not None:
            out = np.logical_or(out, m)
    return out


def distance_point_to_line(px, py, ax, ay, bx, by):
    abx = bx - ax
    aby = by - ay
    apx = px - ax
    apy = py - ay
    denom = abx * abx + aby * aby + 1e-6
    t = max(0.0, min(1.0, (apx * abx + apy * aby) / denom))
    cx = ax + t * abx
    cy = ay + t * aby
    return np.sqrt((px - cx) ** 2 + (py - cy) ** 2), t


def make_line_roi(shape, p1, p2, width=80):
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    p1 = (int(p1[0]), int(p1[1]))
    p2 = (int(p2[0]), int(p2[1]))
    cv2.line(mask, p1, p2, 255, int(width))
    return mask > 0


# ============================================================
# 初始化 SAM2
# ============================================================

def init_sam2():
    print("加载 SAM2...")
    print(f"  设备: {DEVICE}")
    print(f"  模型: {SAM2_CHECKPOINT}")
    print(f"  配置: {SAM2_CONFIG}")

    if not os.path.exists(SAM2_CHECKPOINT):
        print(f"错误: 未找到 SAM2 模型: {SAM2_CHECKPOINT}")
        sys.exit(1)

    model = build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device=DEVICE)
    predictor = SAM2ImagePredictor(model)
    return predictor


# ============================================================
# 运动检测
# ============================================================

def detect_motion_mask(prev_img, curr_img):
    prev_gray = to_gray_enhanced(prev_img)
    curr_gray = to_gray_enhanced(curr_img)

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=0.5,
        levels=4,
        winsize=21,
        iterations=5,
        poly_n=7,
        poly_sigma=1.5,
        flags=0
    )
    magnitude, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    flow_mask = (magnitude > FLOW_THRESHOLD).astype(np.uint8) * 255

    diff = cv2.absdiff(prev_gray, curr_gray)
    diff = cv2.GaussianBlur(diff, (5, 5), 0)
    _, diff_mask = cv2.threshold(diff, FRAME_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)

    motion_mask = cv2.bitwise_or(flow_mask, diff_mask)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel_open)
    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel_close)
    motion_mask = remove_tiny_components(motion_mask, MIN_MOTION_AREA)

    return motion_mask


# ============================================================
# 人物主体区域
# ============================================================

def build_main_subject_region(motion_mask, image_shape):
    h, w = image_shape[:2]
    mask = motion_mask.copy()

    merge_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (MERGE_KERNEL_SIZE, MERGE_KERNEL_SIZE)
    )
    dilate_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (MOTION_DILATE_KERNEL, MOTION_DILATE_KERNEL)
    )

    merged = cv2.dilate(mask, dilate_kernel, iterations=1)
    merged = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, merge_kernel)
    merged = remove_tiny_components(merged, MAIN_SUBJECT_MIN_AREA)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    if num_labels <= 1:
        return None

    best_idx = 1
    best_area = stats[1, cv2.CC_STAT_AREA]
    for i in range(2, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > best_area:
            best_area = area
            best_idx = i

    comp = (labels == best_idx)
    ys, xs = np.where(comp)
    if len(xs) == 0:
        return None

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()

    bw = x2 - x1 + 1
    bh = y2 - y1 + 1

    pad_x = max(BOX_MIN_PAD, int(bw * BOX_EXPAND_X_RATIO))
    pad_y = max(BOX_MIN_PAD, int(bh * BOX_EXPAND_Y_RATIO))

    x1, y1, x2, y2 = clamp_box(x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y, w, h)

    bbox = [x1, y1, x2, y2]

    ref_motion = cv2.dilate(motion_mask, dilate_kernel, iterations=1) > 0
    subject_region = np.zeros((h, w), dtype=bool)
    subject_region[ys, xs] = True

    return {
        "bbox": bbox,
        "subject_region": subject_region,
        "ref_motion": ref_motion
    }


def build_person_prompt_points(main_region, motion_mask, image_shape):
    h, w = image_shape[:2]
    x1, y1, x2, y2 = main_region["bbox"]
    ref_motion = main_region["ref_motion"]

    box_mask = box_to_mask(main_region["bbox"], image_shape)
    pos_seed = np.logical_and(ref_motion, box_mask)

    if pos_seed.sum() == 0:
        pos_seed = main_region["subject_region"]

    pos_points = get_inside_points_from_mask(pos_seed, max_points=8, min_radius=12)

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    if len(pos_points) < 3:
        pos_points.append((cx, cy))
        pos_points.append((cx, max(y1, cy - (y2 - y1) // 4)))
        pos_points.append((cx, min(y2, cy + (y2 - y1) // 4)))

    pos_points = list(dict.fromkeys(pos_points))

    neg_points = []
    outer_pad = 30
    candidates = [
        (x1 - outer_pad, y1 - outer_pad),
        ((x1 + x2) // 2, y1 - outer_pad),
        (x2 + outer_pad, y1 - outer_pad),
        (x1 - outer_pad, (y1 + y2) // 2),
        (x2 + outer_pad, (y1 + y2) // 2),
        (x1 - outer_pad, y2 + outer_pad),
        ((x1 + x2) // 2, y2 + outer_pad),
        (x2 + outer_pad, y2 + outer_pad),
    ]

    for px, py in candidates:
        px, py = clamp_point(px, py, w, h)
        if not box_mask[py, px] and motion_mask[py, px] == 0:
            neg_points.append((px, py))

    points = []
    labels = []

    for p in pos_points:
        px, py = clamp_point(p[0], p[1], w, h)
        points.append((px, py))
        labels.append(1)

    for p in neg_points:
        px, py = clamp_point(p[0], p[1], w, h)
        points.append((px, py))
        labels.append(0)

    return points, labels


# ============================================================
# SAM2 通用分割函数
# ============================================================

def score_mask(mask_bool, sam_score, ref_mask, image_shape, max_ratio):
    h, w = image_shape[:2]
    img_area = h * w
    area = mask_bool.sum()

    if area <= 0:
        return -1e9

    area_ratio = area / float(img_area)

    if area_ratio < MIN_MASK_RATIO:
        return -1e9

    if area_ratio > max_ratio:
        return -1e8

    if ref_mask is None or ref_mask.sum() == 0:
        overlap_ref_ratio = 0.0
        overlap_mask_ratio = 0.0
    else:
        overlap = np.logical_and(mask_bool, ref_mask).sum()
        ref_area = ref_mask.sum()
        overlap_ref_ratio = overlap / float(ref_area + 1)
        overlap_mask_ratio = overlap / float(area + 1)

    x, y, bw, bh = cv2.boundingRect(mask_bool.astype(np.uint8))
    bbox_area = max(1, bw * bh)
    compactness = area / float(bbox_area)

    score = (
        float(sam_score) * 0.28 +
        overlap_ref_ratio * 0.34 +
        overlap_mask_ratio * 0.24 +
        compactness * 0.14
    )
    return score


def predict_sam_box_points(predictor, image, box, points=None, labels=None,
                           ref_mask=None, max_ratio=0.60):
    h, w = image.shape[:2]

    input_box = np.array(box, dtype=np.float32)
    input_box[0], input_box[1], input_box[2], input_box[3] = clamp_box(
        input_box[0], input_box[1], input_box[2], input_box[3], w, h
    )

    if points is not None and len(points) > 0:
        input_points = np.array(points, dtype=np.float32)
        input_labels = np.array(labels, dtype=np.int32)
    else:
        input_points = None
        input_labels = None

    predictor.set_image(image)

    masks, scores, logits = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        box=input_box[None, :],
        multimask_output=True
    )

    if masks is None or len(masks) == 0:
        return np.zeros((h, w), dtype=bool)

    best_idx = -1
    best_score = -1e18

    for i in range(len(masks)):
        mask_bool = masks[i].astype(bool)
        s = score_mask(mask_bool, scores[i], ref_mask, image.shape, max_ratio=max_ratio)
        if s > best_score:
            best_score = s
            best_idx = i

    if best_idx < 0:
        return np.zeros((h, w), dtype=bool)

    return masks[best_idx].astype(bool)


def segment_person_with_sam2(predictor, image, main_region, motion_mask):
    points, labels = build_person_prompt_points(main_region, motion_mask, image.shape)
    box = main_region["bbox"]

    raw_mask = predict_sam_box_points(
        predictor=predictor,
        image=image,
        box=box,
        points=points,
        labels=labels,
        ref_mask=main_region["ref_motion"],
        max_ratio=MAX_MASK_RATIO_MAIN
    )

    # 二次 refine
    refine_points = get_inside_points_from_mask(raw_mask, max_points=8, min_radius=12)
    neg = [(p, l) for p, l in zip(points, labels) if l == 0][:6]

    if len(refine_points) >= 3:
        refine_labels = [1] * len(refine_points)
        for p, l in neg:
            refine_points.append(p)
            refine_labels.append(l)

        refined = predict_sam_box_points(
            predictor=predictor,
            image=image,
            box=box,
            points=refine_points,
            labels=refine_labels,
            ref_mask=main_region["ref_motion"],
            max_ratio=MAX_MASK_RATIO_MAIN
        )

        if refined.sum() > 0:
            raw_mask = refined

    person_mask = postprocess_subject_mask(raw_mask, main_region["ref_motion"])
    return person_mask, points, labels


def postprocess_subject_mask(mask_bool, ref_motion):
    mask_uint8 = mask_bool.astype(np.uint8) * 255

    if mask_uint8.sum() == 0:
        return np.zeros_like(mask_bool, dtype=bool)

    if FINAL_OPEN_KERNEL > 1:
        kernel_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (FINAL_OPEN_KERNEL, FINAL_OPEN_KERNEL)
        )
        mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_OPEN, kernel_open)

    if FINAL_CLOSE_KERNEL > 1:
        kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (FINAL_CLOSE_KERNEL, FINAL_CLOSE_KERNEL)
        )
        mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel_close)

    mask_uint8 = fill_holes(mask_uint8)
    mask_uint8 = remove_tiny_components(mask_uint8, MAIN_SUBJECT_MIN_AREA)

    mask_bool = mask_uint8 > 0
    mask_bool = keep_component_with_max_overlap(mask_bool, ref_motion)

    mask_uint8 = (mask_bool.astype(np.uint8)) * 255
    mask_uint8 = fill_holes(mask_uint8)

    return mask_uint8 > 0


# ============================================================
# 手持杯/壶检测
# ============================================================

def estimate_hand_object_roi(person_mask, motion_mask, image_shape):
    """
    针对当前画面：
    手持杯/壶通常在人下半身前侧、人物 mask 左右外沿附近，并且有运动。
    这里用“人物下半部 + 运动区域 + 人物边缘附近”构造候选 ROI。
    """
    h, w = image_shape[:2]

    person_box = mask_bbox(person_mask, pad=0, image_shape=image_shape)
    if person_box is None:
        return None

    x1, y1, x2, y2 = person_box
    ph = y2 - y1 + 1

    # 主要搜索人物中下部附近，覆盖手和手持物
    search_y1 = y1 + int(ph * 0.35)
    search_y2 = min(h - 1, y2 + int(ph * 0.12))
    search_x1 = max(0, x1 - HAND_OBJECT_ROI_PAD_X)
    search_x2 = min(w - 1, x2 + HAND_OBJECT_ROI_PAD_X)

    search_mask = np.zeros((h, w), dtype=bool)
    search_mask[search_y1:search_y2 + 1, search_x1:search_x2 + 1] = True

    person_dilate_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (HAND_OBJECT_PERSON_DILATE, HAND_OBJECT_PERSON_DILATE)
    )
    person_near = cv2.dilate(person_mask.astype(np.uint8) * 255, person_dilate_kernel, iterations=1) > 0

    motion_bool = motion_mask > 0
    candidate = np.logical_and(search_mask, np.logical_or(motion_bool, person_near))

    # 排除人物内部大部分，仅保留人物边缘/附近。不要完全排除人物，因为手持杯可能贴着手。
    person_erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    person_inner = cv2.erode(person_mask.astype(np.uint8) * 255, person_erode_kernel, iterations=1) > 0
    candidate = np.logical_and(candidate, np.logical_not(person_inner))

    if candidate.sum() < HAND_OBJECT_MIN_AREA:
        # 兜底：直接用人物中下部附近 ROI
        box = [search_x1, search_y1, search_x2, search_y2]
        return box, candidate

    box = mask_bbox(candidate, pad=45, image_shape=image_shape)
    return box, candidate


def segment_hand_object(predictor, image, person_mask, motion_mask):
    h, w = image.shape[:2]

    roi_result = estimate_hand_object_roi(person_mask, motion_mask, image.shape)
    if roi_result is None:
        return np.zeros((h, w), dtype=bool), None

    box, candidate = roi_result
    if box is None:
        return np.zeros((h, w), dtype=bool), None

    x1, y1, x2, y2 = box

    pos_seed = candidate.copy()
    pos_seed = np.logical_and(pos_seed, box_to_mask(box, image.shape))

    points = get_inside_points_from_mask(pos_seed, max_points=4, min_radius=8)

    # 如果没有候选点，就用 ROI 中心
    if len(points) == 0:
        points = [((x1 + x2) // 2, (y1 + y2) // 2)]

    labels = [1] * len(points)

    # 负点：ROI 外围，避免扩到人物大块和桌面
    neg_candidates = [
        (x1 - 20, y1 - 20),
        ((x1 + x2) // 2, y1 - 25),
        (x2 + 20, y1 - 20),
        (x1 - 25, (y1 + y2) // 2),
        (x2 + 25, (y1 + y2) // 2),
        (x1 - 20, y2 + 20),
        ((x1 + x2) // 2, y2 + 25),
        (x2 + 20, y2 + 20),
    ]

    for px, py in neg_candidates:
        px, py = clamp_point(px, py, w, h)
        points.append((px, py))
        labels.append(0)

    obj_mask = predict_sam_box_points(
        predictor=predictor,
        image=image,
        box=box,
        points=points,
        labels=labels,
        ref_mask=pos_seed,
        max_ratio=MAX_MASK_RATIO_OBJECT
    )

    # 后处理：限制在 ROI 内，并尽量去掉人物主体大块
    roi_mask = box_to_mask(box, image.shape)
    obj_mask = np.logical_and(obj_mask, roi_mask)

    person_erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    person_inner = cv2.erode(person_mask.astype(np.uint8) * 255, person_erode_kernel, iterations=1) > 0
    obj_mask = np.logical_and(obj_mask, np.logical_not(person_inner))

    max_area = int(h * w * HAND_OBJECT_MAX_AREA_RATIO)
    obj_mask = keep_components_by_area(obj_mask, HAND_OBJECT_MIN_AREA, max_area=max_area)

    # 只保留与候选区域重叠的主要成分
    if obj_mask.sum() > 0 and pos_seed.sum() > 0:
        obj_mask = keep_component_with_max_overlap(obj_mask, pos_seed)

    return obj_mask, box


# ============================================================
# 高脚杯检测
# ============================================================

def estimate_glass_roi(person_mask, hand_object_mask, image_shape):
    """
    高脚杯通常在人前方桌面上，在手持杯下方或附近。
    这里用手持杯位置优先；如果没有手持杯，就用人物 bbox 下方中部。
    """
    h, w = image_shape[:2]

    person_box = mask_bbox(person_mask, pad=0, image_shape=image_shape)
    if person_box is None:
        return None

    px1, py1, px2, py2 = person_box
    pcx = (px1 + px2) // 2

    hand_box = mask_bbox(hand_object_mask, pad=0, image_shape=image_shape) if hand_object_mask is not None else None

    if hand_box is not None:
        hx1, hy1, hx2, hy2 = hand_box
        hcx = (hx1 + hx2) // 2
        hcy = (hy1 + hy2) // 2

        # 高脚杯大概率在手持杯下方偏右/偏中，扩大搜索
        x1 = hcx - GLASS_ROI_PAD_X
        x2 = hcx + GLASS_ROI_PAD_X
        y1 = hcy - 20
        y2 = hcy + GLASS_ROI_PAD_Y_DOWN
    else:
        # 兜底：人物下半部分前方
        x1 = pcx - GLASS_ROI_PAD_X
        x2 = pcx + GLASS_ROI_PAD_X
        y1 = py1 + int((py2 - py1) * 0.55)
        y2 = min(h - 1, py2 + GLASS_ROI_PAD_Y_DOWN)

    x1, y1, x2, y2 = clamp_box(x1, y1, x2, y2, w, h)
    return [x1, y1, x2, y2]


def build_glass_candidate_mask(curr_img, prev_img, roi_box, person_mask):
    """
    高脚杯可能不动，因此用边缘 + 亮度 + 弱运动综合。
    对透明玻璃不保证完美，但可作为 SAM 提示。
    """
    h, w = curr_img.shape[:2]
    x1, y1, x2, y2 = roi_box

    roi = curr_img[y1:y2 + 1, x1:x2 + 1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # 边缘
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 35, 110)

    # 高光/亮边
    local_mean = cv2.GaussianBlur(gray, (15, 15), 0)
    bright = cv2.subtract(gray, local_mean)
    _, bright_mask = cv2.threshold(bright, 12, 255, cv2.THRESH_BINARY)

    cand = cv2.bitwise_or(edges, bright_mask)

    if prev_img is not None:
        prev_roi = prev_img[y1:y2 + 1, x1:x2 + 1]
        prev_gray = cv2.cvtColor(prev_roi, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(prev_gray, gray)
        _, diff_mask = cv2.threshold(diff, 6, 255, cv2.THRESH_BINARY)
        cand = cv2.bitwise_or(cand, diff_mask)

    # 强化细长结构
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 13))
    kernel_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, kernel_v)
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, kernel_c)
    cand = remove_tiny_components(cand, GLASS_MIN_AREA)

    full = np.zeros((h, w), dtype=np.uint8)
    full[y1:y2 + 1, x1:x2 + 1] = cand

    # 排除人物内部，避免把人衣服当杯子
    person_dilate = cv2.dilate(person_mask.astype(np.uint8) * 255,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                               iterations=1) > 0
    full_bool = full > 0
    full_bool = np.logical_and(full_bool, np.logical_not(person_dilate))

    return full_bool


def segment_glass(predictor, image, prev_img, person_mask, hand_object_mask):
    h, w = image.shape[:2]

    roi_box = estimate_glass_roi(person_mask, hand_object_mask, image.shape)
    if roi_box is None:
        return np.zeros((h, w), dtype=bool), None

    candidate = build_glass_candidate_mask(image, prev_img, roi_box, person_mask)
    roi_mask = box_to_mask(roi_box, image.shape)

    # 取点
    points = get_inside_points_from_mask(candidate, max_points=5, min_radius=6)
    labels = [1] * len(points)

    # 如果候选太少，使用 ROI 中下部中心作为提示，让 SAM 尝试找玻璃
    x1, y1, x2, y2 = roi_box
    if len(points) == 0:
        cx = (x1 + x2) // 2
        cy = y1 + int((y2 - y1) * 0.55)
        points = [(cx, cy)]
        labels = [1]

    neg_candidates = [
        (x1 - 20, y1 - 20),
        ((x1 + x2) // 2, y1 - 25),
        (x2 + 20, y1 - 20),
        (x1 - 25, (y1 + y2) // 2),
        (x2 + 25, (y1 + y2) // 2),
        (x1 - 20, y2 + 20),
        ((x1 + x2) // 2, y2 + 25),
        (x2 + 20, y2 + 20),
    ]

    for px, py in neg_candidates:
        px, py = clamp_point(px, py, w, h)
        points.append((px, py))
        labels.append(0)

    ref_mask = candidate if candidate.sum() > 0 else roi_mask

    glass_mask = predict_sam_box_points(
        predictor=predictor,
        image=image,
        box=roi_box,
        points=points,
        labels=labels,
        ref_mask=ref_mask,
        max_ratio=MAX_MASK_RATIO_OBJECT
    )

    # 限制在 ROI，排除人物
    glass_mask = np.logical_and(glass_mask, roi_mask)

    person_dilate = cv2.dilate(person_mask.astype(np.uint8) * 255,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
                               iterations=1) > 0
    glass_mask = np.logical_and(glass_mask, np.logical_not(person_dilate))

    max_area = int(h * w * GLASS_MAX_AREA_RATIO)
    glass_mask = keep_components_by_area(glass_mask, GLASS_MIN_AREA, max_area=max_area)

    if glass_mask.sum() > 0 and ref_mask.sum() > 0:
        # 高脚杯有时由杯身和杯杆组成，不能只保留一个小块；
        # 这里保留 ROI 内与 ref 有重叠的所有合理块。
        pass

    return glass_mask, roi_box


# ============================================================
# 液体流检测
# ============================================================

def estimate_pour_points(hand_object_mask, glass_mask, person_mask, image_shape):
    """
    估计液体起点和终点：
    - 起点：手持杯/壶 mask 下方区域
    - 终点：高脚杯 mask 上方/中心
    """
    h, w = image_shape[:2]

    hand_box = mask_bbox(hand_object_mask, pad=0, image_shape=image_shape) if hand_object_mask is not None else None
    glass_box = mask_bbox(glass_mask, pad=0, image_shape=image_shape) if glass_mask is not None else None
    person_box = mask_bbox(person_mask, pad=0, image_shape=image_shape)

    if hand_box is None or glass_box is None:
        return None

    hx1, hy1, hx2, hy2 = hand_box
    gx1, gy1, gx2, gy2 = glass_box

    # hand object 出液口：通常取手持物靠近高脚杯的一侧、偏下位置
    glass_cx = (gx1 + gx2) // 2
    if glass_cx >= (hx1 + hx2) // 2:
        start_x = hx2
    else:
        start_x = hx1
    start_y = hy1 + int((hy2 - hy1) * 0.65)

    # 高脚杯杯口附近：取 glass bbox 上部中心
    end_x = (gx1 + gx2) // 2
    end_y = gy1 + int((gy2 - gy1) * 0.20)

    start_x, start_y = clamp_point(start_x, start_y, w, h)
    end_x, end_y = clamp_point(end_x, end_y, w, h)

    return (start_x, start_y), (end_x, end_y)


def detect_liquid_flow(curr_img, prev_img, person_mask, hand_object_mask, glass_mask):
    h, w = curr_img.shape[:2]

    points = estimate_pour_points(hand_object_mask, glass_mask, person_mask, curr_img.shape)
    if points is None or prev_img is None:
        return np.zeros((h, w), dtype=bool), None

    p_start, p_end = points

    line_roi = make_line_roi(curr_img.shape, p_start, p_end, width=LIQUID_LINE_WIDTH)

    curr_gray = cv2.cvtColor(curr_img, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.cvtColor(prev_img, cv2.COLOR_BGR2GRAY)

    curr_gray_blur = cv2.GaussianBlur(curr_gray, (3, 3), 0)
    prev_gray_blur = cv2.GaussianBlur(prev_gray, (3, 3), 0)

    diff = cv2.absdiff(curr_gray_blur, prev_gray_blur)
    _, diff_mask = cv2.threshold(diff, LIQUID_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)

    # 高光/亮细线增强
    local_bg = cv2.GaussianBlur(curr_gray, (21, 21), 0)
    bright = cv2.subtract(curr_gray, local_bg)
    _, bright_mask = cv2.threshold(bright, LIQUID_BRIGHT_THRESHOLD, 255, cv2.THRESH_BINARY)

    # 边缘细线
    edges = cv2.Canny(curr_gray_blur, 30, 100)

    candidate = cv2.bitwise_or(diff_mask, bright_mask)
    candidate = cv2.bitwise_or(candidate, edges)

    candidate_bool = candidate > 0
    candidate_bool = np.logical_and(candidate_bool, line_roi)

    # 排除人物主体内部大部分，但允许靠近手/杯口位置
    person_erode = cv2.erode(person_mask.astype(np.uint8) * 255,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
                             iterations=1) > 0
    candidate_bool = np.logical_and(candidate_bool, np.logical_not(person_erode))

    # 排除已分出的手持杯/高脚杯主体，保留它们之间的细线
    solid_mask = np.zeros((h, w), dtype=bool)
    if hand_object_mask is not None:
        solid_mask = np.logical_or(solid_mask, hand_object_mask)
    if glass_mask is not None:
        solid_mask = np.logical_or(solid_mask, glass_mask)

    solid_erode = cv2.erode(solid_mask.astype(np.uint8) * 255,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                            iterations=1) > 0
    candidate_bool = np.logical_and(candidate_bool, np.logical_not(solid_erode))

    # 方向和连通域筛选：只保留靠近连接线的细小区域
    cand_uint8 = candidate_bool.astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cand_uint8, connectivity=8)

    out = np.zeros((h, w), dtype=bool)

    ax, ay = p_start
    bx, by = p_end

    max_area = int(h * w * LIQUID_MAX_AREA_RATIO)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < LIQUID_MIN_AREA or area > max_area:
            continue

        cx, cy = centroids[i]
        dist, t = distance_point_to_line(cx, cy, ax, ay, bx, by)

        # t 限制在起点到终点之间，dist 限制距离线不要太远
        if dist <= LIQUID_LINE_WIDTH * 0.45 and 0.0 <= t <= 1.0:
            out[labels == i] = True

    # 细线形态学连接
    out_uint8 = out.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 5))
    out_uint8 = cv2.morphologyEx(out_uint8, cv2.MORPH_CLOSE, kernel)
    out_uint8 = remove_tiny_components(out_uint8, LIQUID_MIN_AREA)

    return out_uint8 > 0, (p_start, p_end)


# ============================================================
# 单视角处理
# ============================================================

def process_view(predictor, curr_img, prev_img, view_name, frame_name):
    h, w = curr_img.shape[:2]

    debug_dir = os.path.join(VIS_DEBUG_DIR, frame_name)
    ensure_dir(debug_dir)

    empty = np.zeros((h, w), dtype=bool)

    if prev_img is None:
        return {
            "person": empty.copy(),
            "hand_object": empty.copy(),
            "glass": empty.copy(),
            "liquid": empty.copy(),
            "final": empty.copy()
        }

    motion_mask = detect_motion_mask(prev_img, curr_img)

    if SAVE_DEBUG:
        cv2.imwrite(os.path.join(debug_dir, f"{view_name}_motion.jpg"), motion_mask)

    main_region = build_main_subject_region(motion_mask, curr_img.shape)

    if main_region is None:
        return {
            "person": empty.copy(),
            "hand_object": empty.copy(),
            "glass": empty.copy(),
            "liquid": empty.copy(),
            "final": empty.copy()
        }

    # 1. 人物
    person_mask, person_points, person_labels = segment_person_with_sam2(
        predictor, curr_img, main_region, motion_mask
    )

    # 2. 手持杯/壶/shaker
    hand_object_mask, hand_box = segment_hand_object(
        predictor, curr_img, person_mask, motion_mask
    )

    # 3. 高脚杯
    glass_mask, glass_box = segment_glass(
        predictor, curr_img, prev_img, person_mask, hand_object_mask
    )

    # 4. 液体流
    liquid_mask, liquid_points = detect_liquid_flow(
        curr_img, prev_img, person_mask, hand_object_mask, glass_mask
    )

    final_mask = union_masks(person_mask, hand_object_mask, glass_mask, liquid_mask)

    if SAVE_DEBUG:
        vis = curr_img.copy()

        # final overlay
        overlay = vis.copy()
        overlay[person_mask] = (
            overlay[person_mask].astype(np.float32) * 0.45 +
            np.array([0, 0, 200], dtype=np.float32) * 0.55
        ).astype(np.uint8)

        overlay[hand_object_mask] = (
            overlay[hand_object_mask].astype(np.float32) * 0.35 +
            np.array([0, 180, 255], dtype=np.float32) * 0.65
        ).astype(np.uint8)

        overlay[glass_mask] = (
            overlay[glass_mask].astype(np.float32) * 0.35 +
            np.array([255, 160, 0], dtype=np.float32) * 0.65
        ).astype(np.uint8)

        overlay[liquid_mask] = (
            overlay[liquid_mask].astype(np.float32) * 0.25 +
            np.array([255, 255, 255], dtype=np.float32) * 0.75
        ).astype(np.uint8)

        vis = cv2.addWeighted(vis, 0.65, overlay, 0.35, 0)

        # bbox
        if main_region is not None:
            x1, y1, x2, y2 = main_region["bbox"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, "person_roi", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if hand_box is not None:
            x1, y1, x2, y2 = hand_box
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 180, 255), 2)
            cv2.putText(vis, "hand_object_roi", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)

        if glass_box is not None:
            x1, y1, x2, y2 = glass_box
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 160, 0), 2)
            cv2.putText(vis, "glass_roi", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 160, 0), 2)

        if liquid_points is not None:
            p1, p2 = liquid_points
            cv2.line(vis, p1, p2, (255, 255, 255), 2)
            cv2.circle(vis, p1, 5, (255, 255, 255), -1)
            cv2.circle(vis, p2, 5, (255, 255, 255), -1)
            cv2.putText(vis, "liquid_line", p1,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # 人物点
        for i, (px, py) in enumerate(person_points):
            if person_labels[i] == 1:
                cv2.circle(vis, (px, py), 4, (0, 255, 0), -1)
            else:
                cv2.drawMarker(vis, (px, py), (255, 0, 0),
                               markerType=cv2.MARKER_CROSS,
                               markerSize=10,
                               thickness=2)

        cv2.imwrite(os.path.join(debug_dir, f"{view_name}_debug_all.jpg"), vis)

        # 单独保存每类 mask 可视化
        cv2.imwrite(os.path.join(debug_dir, f"{view_name}_person_mask.png"),
                    person_mask.astype(np.uint8) * 255)
        cv2.imwrite(os.path.join(debug_dir, f"{view_name}_hand_object_mask.png"),
                    hand_object_mask.astype(np.uint8) * 255)
        cv2.imwrite(os.path.join(debug_dir, f"{view_name}_glass_mask.png"),
                    glass_mask.astype(np.uint8) * 255)
        cv2.imwrite(os.path.join(debug_dir, f"{view_name}_liquid_mask.png"),
                    liquid_mask.astype(np.uint8) * 255)
        cv2.imwrite(os.path.join(debug_dir, f"{view_name}_final_mask.png"),
                    final_mask.astype(np.uint8) * 255)

    return {
        "person": person_mask,
        "hand_object": hand_object_mask,
        "glass": glass_mask,
        "liquid": liquid_mask,
        "final": final_mask
    }


# ============================================================
# 保存输出
# ============================================================

def save_mask(path, mask_bool):
    ensure_dir(os.path.dirname(path))
    cv2.imwrite(path, mask_bool.astype(np.uint8) * 255)


def save_outputs(frame_name, view_name, original_img, masks_dict):
    final_mask_bool = masks_dict["final"]

    ensure_dir(os.path.join(MASKS_DIR, "static", frame_name))
    ensure_dir(os.path.join(MASKS_DIR, "dynamic", frame_name))
    ensure_dir(os.path.join(MASKS_DIR, "final", frame_name))
    ensure_dir(os.path.join(MASKS_DIR, "person", frame_name))
    ensure_dir(os.path.join(MASKS_DIR, "hand_object", frame_name))
    ensure_dir(os.path.join(MASKS_DIR, "glass", frame_name))
    ensure_dir(os.path.join(MASKS_DIR, "liquid", frame_name))

    ensure_dir(os.path.join(STATIC_IMAGES_DIR, frame_name))
    ensure_dir(os.path.join(DYNAMIC_IMAGES_DIR, frame_name))

    h, w = original_img.shape[:2]

    mask_uint8 = final_mask_bool.astype(np.uint8) * 255
    static_mask_uint8 = 255 - mask_uint8

    # 兼容原来的 dynamic/static mask
    cv2.imwrite(
        os.path.join(MASKS_DIR, "dynamic", frame_name, f"{view_name}.png"),
        mask_uint8
    )
    cv2.imwrite(
        os.path.join(MASKS_DIR, "static", frame_name, f"{view_name}.png"),
        static_mask_uint8
    )

    # 新增分类 mask
    save_mask(os.path.join(MASKS_DIR, "final", frame_name, f"{view_name}.png"),
              masks_dict["final"])
    save_mask(os.path.join(MASKS_DIR, "person", frame_name, f"{view_name}.png"),
              masks_dict["person"])
    save_mask(os.path.join(MASKS_DIR, "hand_object", frame_name, f"{view_name}.png"),
              masks_dict["hand_object"])
    save_mask(os.path.join(MASKS_DIR, "glass", frame_name, f"{view_name}.png"),
              masks_dict["glass"])
    save_mask(os.path.join(MASKS_DIR, "liquid", frame_name, f"{view_name}.png"),
              masks_dict["liquid"])

    # 输出合成图
    if mask_uint8.sum() > 0:
        alpha = cv2.GaussianBlur(mask_uint8, (7, 7), 0).astype(np.float32) / 255.0
    else:
        alpha = np.zeros((h, w), dtype=np.float32)

    alpha_3d = alpha[:, :, None]

    original_float = original_img.astype(np.float32)
    black = np.zeros_like(original_float)

    dynamic_img = original_float * alpha_3d + black * (1.0 - alpha_3d)
    static_img = original_float * (1.0 - alpha_3d) + black * alpha_3d

    dynamic_img = np.clip(dynamic_img, 0, 255).astype(np.uint8)
    static_img = np.clip(static_img, 0, 255).astype(np.uint8)

    cv2.imwrite(
        os.path.join(DYNAMIC_IMAGES_DIR, frame_name, f"{view_name}.jpg"),
        dynamic_img
    )
    cv2.imwrite(
        os.path.join(STATIC_IMAGES_DIR, frame_name, f"{view_name}.jpg"),
        static_img
    )


# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 70)
    print("动静分离 Demo - 人物 + 手持杯/壶 + 高脚杯 + 液体流增强版")
    print("只处理前 5 帧")
    print("=" * 70)

    predictor = init_sam2()

    ensure_dir(STATIC_IMAGES_DIR)
    ensure_dir(DYNAMIC_IMAGES_DIR)
    ensure_dir(MASKS_DIR)
    ensure_dir(VIS_DEBUG_DIR)

    if not os.path.exists(OUTPUT_DIR):
        print(f"错误: OUTPUT_DIR 不存在: {OUTPUT_DIR}")
        return

    all_frames = sorted([
        d for d in os.listdir(OUTPUT_DIR)
        if os.path.isdir(os.path.join(OUTPUT_DIR, d)) and d.startswith("frame_")
    ])

    if len(all_frames) == 0:
        print(f"错误: 在 {OUTPUT_DIR} 中未找到 frame_xxxx 文件夹")
        return

    frame_dirs = all_frames[:MAX_FRAMES]

    print(f"共发现 {len(all_frames)} 帧，本 Demo 只处理前 {len(frame_dirs)} 帧")
    for f in frame_dirs:
        print(f"  - {f}")

    prev_frames = {}

    for frame_dir in tqdm(frame_dirs, desc="处理进度"):
        frame_path = os.path.join(OUTPUT_DIR, frame_dir)
        frame_name = os.path.basename(frame_dir)

        views = sorted([
            f for f in os.listdir(frame_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])

        curr_frames = {}

        for view_file in views:
            view_name = os.path.splitext(view_file)[0]
            view_path = os.path.join(frame_path, view_file)

            curr_img = read_image(view_path)
            if curr_img is None:
                print(f"\n警告: 无法读取图像 {view_path}")
                continue

            prev_img = prev_frames.get(view_name, None)

            try:
                masks_dict = process_view(
                    predictor=predictor,
                    curr_img=curr_img,
                    prev_img=prev_img,
                    view_name=view_name,
                    frame_name=frame_name
                )

                save_outputs(
                    frame_name=frame_name,
                    view_name=view_name,
                    original_img=curr_img,
                    masks_dict=masks_dict
                )

            except Exception as e:
                print(f"\n错误 {frame_name}/{view_name}: {e}")
                import traceback
                traceback.print_exc()

                empty = np.zeros(curr_img.shape[:2], dtype=bool)
                masks_dict = {
                    "person": empty.copy(),
                    "hand_object": empty.copy(),
                    "glass": empty.copy(),
                    "liquid": empty.copy(),
                    "final": empty.copy()
                }

                save_outputs(
                    frame_name=frame_name,
                    view_name=view_name,
                    original_img=curr_img,
                    masks_dict=masks_dict
                )

            curr_frames[view_name] = curr_img

        prev_frames = curr_frames

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "=" * 70)
    print("处理完成!")
    print(f"本次共处理 {len(frame_dirs)} 帧")
    print("输出目录:")
    print(f"  静态图像: {STATIC_IMAGES_DIR}")
    print(f"  动态图像: {DYNAMIC_IMAGES_DIR}")
    print(f"  掩码: {MASKS_DIR}")
    print(f"  调试可视化: {VIS_DEBUG_DIR}")
    """
    print("分类 mask:")
    print(f"  人物: {os.path.join(MASKS_DIR, 'person')}")
    print(f"  手持杯/壶: {os.path.join(MASKS_DIR, 'hand_object')}")
    print(f"  高脚杯: {os.path.join(MASKS_DIR, 'glass')}")
    print(f"  液体流: {os.path.join(MASKS_DIR, 'liquid')}")
    print(f"  最终合并: {os.path.join(MASKS_DIR, 'final')}")
    print("=" * 70)
    """

if __name__ == "__main__":
    main()
