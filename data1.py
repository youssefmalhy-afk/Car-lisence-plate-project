"""Data pipeline: read annotations, build the table, clean, split, make arrays.

All paths are passed in (they come from configs/base.yaml), nothing is hard-coded.
"""
import hashlib
import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png')


def read_boxes(xml_path):
    """Return a list of (xmin, ymin, xmax, ymax) from one Pascal-VOC xml file."""
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall('object'):
        bb = obj.find('bndbox')
        boxes.append(tuple(int(float(bb.find(k).text)) for k in ['xmin', 'ymin', 'xmax', 'ymax']))
    return boxes


def file_md5(path):
    """MD5 hash of a file's bytes (used to find exact duplicate images)."""
    with open(path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()


def build_dataframe(images_path, ann_path):
    """Build one row per image from the images and annotation folders.

    When an image has several plates, the largest box is kept as the target and
    ``n_plates`` records how many there were. Also adds the relative box features
    (rel_w, rel_h, rel_area, cx, cy, aspect) and image quality (brightness, blur).
    """
    image_files = sorted(f for f in os.listdir(images_path) if f.lower().endswith(IMAGE_EXTENSIONS))
    rows = []
    for fname in image_files:
        stem = os.path.splitext(fname)[0]
        img_path = os.path.join(images_path, fname)
        xml_path = os.path.join(ann_path, stem + '.xml')
        if not os.path.exists(xml_path):
            continue
        img = cv2.imread(img_path)
        if img is None:
            print("Cannot read:", fname)
            continue
        h, w = img.shape[:2]
        boxes = read_boxes(xml_path)
        if len(boxes) == 0:
            continue
        biggest = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        rows.append({
            'file': fname, 'width': w, 'height': h, 'n_plates': len(boxes),
            'xmin': biggest[0], 'ymin': biggest[1], 'xmax': biggest[2], 'ymax': biggest[3],
            'md5': file_md5(img_path),
            'brightness': gray.mean(),
            'blur': cv2.Laplacian(gray, cv2.CV_64F).var(),
        })
    df = pd.DataFrame(rows)
    df['rel_w'] = (df.xmax - df.xmin) / df.width
    df['rel_h'] = (df.ymax - df.ymin) / df.height
    df['rel_area'] = df.rel_w * df.rel_h
    df['cx'] = (df.xmin + df.xmax) / 2 / df.width
    df['cy'] = (df.ymin + df.ymax) / 2 / df.height
    df['aspect'] = (df.xmax - df.xmin) / (df.ymax - df.ymin)
    return df


def clean_dataframe(df):
    """Drop exact duplicate images (same MD5) and invalid boxes.

    A box is invalid if it lies outside the image or has zero or negative size.
    Returns a new dataframe with a fresh index.
    """
    n0 = len(df)
    df = df.drop_duplicates(subset='md5').reset_index(drop=True)
    n_dups = n0 - len(df)
    bad = ((df.xmin < 0) | (df.ymin < 0) | (df.xmax > df.width) | (df.ymax > df.height)
           | (df.xmax <= df.xmin) | (df.ymax <= df.ymin))
    df = df[~bad].reset_index(drop=True)
    print(f"Removed {n_dups} duplicates and {int(bad.sum())} invalid boxes -> {len(df)} images left")
    return df


def split_data(df, seed=42):
    """Split 70 / 15 / 15 into train, val, test, stratified on ``multi``.

    ``multi`` is 1 when the image has more than one plate. It is added to the
    dataframe if missing. Returns three dataframes with reset indexes.
    """
    df = df.copy()
    df['multi'] = (df.n_plates > 1).astype(int)
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df.multi, random_state=seed)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df.multi, random_state=seed)
    return (train_df.reset_index(drop=True),
            val_df.reset_index(drop=True),
            test_df.reset_index(drop=True))


def check_no_leakage(train_df, val_df, test_df):
    """Raise AssertionError if a filename or an identical image (MD5) is in two splits."""
    splits = {'train': train_df, 'val': val_df, 'test': test_df}
    pairs = [('train', 'val'), ('train', 'test'), ('val', 'test')]
    for a, b in pairs:
        assert not (set(splits[a].file) & set(splits[b].file)), f"{a}/{b} share files"
        assert not (set(splits[a].md5) & set(splits[b].md5)), f"{a}/{b} share an identical image"
    print("OK: no filename and no identical image appears in two splits")


def load_image(path, size=128):
    """Read an image file -> RGB, resized to (size, size), pixels in 0..1."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size))
    return img.astype('float32') / 255.0


def box_to_relative(row):
    """Pixel box -> [xmin, ymin, xmax, ymax] as fractions of the image size."""
    return [row.xmin / row.width, row.ymin / row.height,
            row.xmax / row.width, row.ymax / row.height]


def build_arrays(df, images_path, size=128):
    """Build (X, y) for one split.

    X has shape (n, size, size, 3), float32 in 0..1.
    y has shape (n, 4), relative boxes in 0..1.
    """
    X = np.stack([load_image(os.path.join(images_path, f), size) for f in df.file])
    y = np.array([box_to_relative(r) for r in df.itertuples()], dtype='float32')
    return X, y
