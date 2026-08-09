"""Shared settings for the road-scene segmentation model.

The one entry here that changes results rather than paths is VOID_CLASS.
CamVid labels every pixel, including ones the annotators could not identify,
as class `Void`. Counting those pixels as predictions the model got wrong --
or right -- makes the accuracy number meaningless, so every metric in this
project masks them out first.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGES_DIR = os.path.join(BASE_DIR, "images")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
MODEL_PKL = os.path.join(BASE_DIR, "segmentation_model.pkl")
MODEL_ONNX = os.path.join(BASE_DIR, "segmentation_model.onnx")
MODEL_ONNX_INT8 = os.path.join(BASE_DIR, "segmentation_model_int8.onnx")
CODES_PATH = os.path.join(DATA_DIR, "codes.txt")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")

# CamVid Tiny: 100 frames at 128x96, one label mask per frame.
IMG_SIZE = (96, 128)        # (height, width) -- the size the images ship at
VOID_CLASS = "Void"
VALID_PCT = 0.2
SEED = 42

# ImageNet statistics: the ResNet-34 encoder arrives pretrained on ImageNet
# and fastai normalises with these, so inference has to match.
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# A stable colour per class, so two different runs produce comparable overlays.
# Roughly follows the CamVid convention: road dark purple, sky blue, and so on.
PALETTE = {
    "Animal": (64, 128, 64), "Archway": (192, 0, 128), "Bicyclist": (0, 128, 192),
    "Bridge": (0, 128, 64), "Building": (128, 0, 0), "Car": (64, 0, 128),
    "CartLuggagePram": (64, 0, 192), "Child": (192, 128, 64),
    "Column_Pole": (192, 192, 128), "Fence": (64, 64, 128),
    "LaneMkgsDriv": (128, 0, 192), "LaneMkgsNonDriv": (192, 0, 64),
    "Misc_Text": (128, 128, 64), "MotorcycleScooter": (192, 0, 192),
    "OtherMoving": (128, 64, 64), "ParkingBlock": (64, 192, 128),
    "Pedestrian": (64, 64, 0), "Road": (128, 64, 128),
    "RoadShoulder": (128, 128, 192), "Sidewalk": (0, 0, 192),
    "SignSymbol": (192, 128, 128), "Sky": (128, 128, 128),
    "SUVPickupTruck": (64, 128, 192), "TrafficCone": (0, 0, 64),
    "TrafficLight": (0, 64, 64), "Train": (192, 64, 128),
    "Tree": (128, 128, 0), "Truck_Bus": (192, 128, 192),
    "Tunnel": (64, 0, 64), "VegetationMisc": (192, 192, 0),
    "Void": (0, 0, 0), "Wall": (64, 192, 0),
}
