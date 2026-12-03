#!/bin/env python
# -*- coding: utf-8 -*-

# Copyright (C) 2026 ElderLab & authors. All rights reserved.
# Do not copy or distribute without authorization.

r'''Extract appearance features and static attributes from vehicle detections, storing them in the database.

    Author: Helio Perroni Filho
'''


from config.config_tools import expand_relative_paths
from config.defaults import get_cfg_defaults
from detection.detection import Detection
from mot.attributes import AttributeExtractorMixed, SpeedEstimator, STATIC_ATTRIBUTES
from reid.feature_extractor import FeatureExtractor
from reid.vehicle_reid.load_model import load_model_from_opts
from tools.preprocessing import create_extractor

from viewsai_database import Database

import cv2 as cv
import numpy as np
import torch

from tqdm import tqdm
from yacs.config import CfgNode

from argparse import ArgumentParser
from contextlib import closing
from itertools import count
from pathlib import Path


QUERY_VIDEOS = """
SELECT
    Video."id" AS "video_id",
    Camera."location" AS "location",
    Period."name" AS "period",
    Video."camera_id" AS "camera",
    Video."name" AS "video_name"
FROM Video
INNER JOIN Camera ON Camera."id" = Video."camera_id"
INNER JOIN Period ON Period."id" = Video."period_id"
ORDER BY "location", "period", "camera", "video_name"
""".strip()


QUERY_DETECTIONS = """
SELECT
    Detection."id" AS "detection_id",
    "score",
    "category",
    "x1", "y1",
    "x2", "y2"
FROM Detection
INNER JOIN Tracklet ON Tracklet."id" = Detection."track_id"
INNER JOIN Video ON Video."id" = Tracklet."video_id"
WHERE Video."id" = ?
  AND Detection."frame_number" = ?
ORDER BY "frame_number"
""".strip()

INSERT_ATTRIBUTES = f"""
INSERT INTO "Attributes" (
  "detection_id",
  "color",
  "type"
)
VALUES ({', '.join('?' * 3)})
"""


class AttributeExtractor:
    r'''Extract static attributes and re-ID features for detections.
    '''
    def __init__(self, cfg: CfgNode):
        r'''Create a new attribute extractor.
        '''
        if len(cfg.SYSTEM.GPU_IDS) == 0:
            device = torch.device("cpu")
        else:
            device = torch.device(f"cuda:{min(map(int, cfg.SYSTEM.GPU_IDS))}")

        reid_model = load_model_from_opts(
            cfg.MOT.REID_MODEL_OPTS,
            ckpt=cfg.MOT.REID_MODEL_CKPT,
            remove_classifier=True,
        )

        if cfg.MOT.REID_FP16:
            reid_model.half()

        reid_model.to(device)
        reid_model.eval()

        self.reid_extractor = create_extractor(
            FeatureExtractor,
            batch_size=cfg.MOT.REID_BATCHSIZE,
            model=reid_model,
        )

        static_models = {
            name: path
            for item in cfg.MOT.STATIC_ATTRIBUTES
            for name, path in item.items()
            if name in STATIC_ATTRIBUTES
        }

        self.attribute_extractor = AttributeExtractorMixed(
            static_models,
            cfg.MOT.ATTRIBUTE_INFER_FP16,
            device,
            cfg.MOT.ATTRIBUTE_INFER_BATCHSIZE,
        )

    def extract(self, frame: np.ndarray, detections: list[Detection]):
        r'''Extract static attributes for detections in a BGR uint8 image.
        '''
        # The image transforms used by the extractors expect RGB.
        rgb_frame = np.ascontiguousarray(frame[:, :, ::-1])
        boxes = [detection.tlwh.tolist() for detection in detections]
        features = self.reid_extractor(rgb_frame, boxes)
        features_tensor = torch.as_tensor(features)

        attributes = self.attribute_extractor(rgb_frame, boxes, features_tensor)

        for index, detection in enumerate(detections):
            detection.feature = features[index]
            detection.static_attributes = {name: values[index] for name, values in attributes.items()}

        return detections


def loadVideo(path):
    r'''Load a video's frames.
    '''
    video = cv.VideoCapture(str(path))
    while True:
        (ok, frame) = video.read()
        if not ok:
            return

        yield frame


def queryDetections(database, video_id, frame_number):
    r'''Return the detection bounding boxes in a particular video frame, along with their ID's.
    '''
    detections = list()
    for (id, score, category, x1, y1, x2, y2) in database(QUERY_DETECTIONS, (video_id, frame_number)):
        bounding_box = [x1, y1, x2 - x1, y2 - y1]
        detection = Detection(bounding_box, score, category)
        detection.id = id
        detections.append(detection)

    return detections


def saveCrop(detection, frame):
    (x, y, w, h) = detection.tlwh
    x1 = int(x)
    y1 = int(y)
    x2 = int(x + w)
    y2 = int(y + h)

    cv.imwrite(f'{detection.id}.png', frame[y1:y2, x1:x2])


def extractFeatures(database, cfg, overwrite):
    r'''Extract appearance vector and attributes from detected vehicles, writing results to the database.
    '''
    path_cameras = Path(cfg.PATH_CAMERAS)

    print('Loading attribute extractor...')
    attributes = AttributeExtractor(cfg)

    if overwrite:
        with database:
            database('DELETE FROM "Attributes"')

    print('Querying database...')
    with tqdm(desc='Querying') as pbar:
        for (video_id, location, period, camera, video_name) in database(QUERY_VIDEOS):
            with database:
                path_video = path_cameras / location / period / f'{camera:02}' / f'{video_name}.mp4'
                for (frame_number, frame) in zip(count(1), loadVideo(path_video)):
                    detections = queryDetections(database, video_id, frame_number)
                    if not detections:
                        continue

                    attributes.extract(frame, detections)

                    for detection in detections:
                        vehicle_color = detection.static_attributes['color']
                        vehicle_type = detection.static_attributes['type']
                        database(INSERT_ATTRIBUTES, (detection.id, vehicle_color.tobytes(), vehicle_type.tobytes()))

                    pbar.update(1)


def main():
    r'''Main entry point.
    '''
    parser = ArgumentParser()
    parser.add_argument("--config", help="config yaml file", default='extract_attributes.yaml')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    cfg = get_cfg_defaults()
    cfg.merge_from_file(Path(cfg.SYSTEM.CFG_DIR) / args.config)
    cfg = expand_relative_paths(cfg)
    cfg.freeze()

    with closing(Database(cfg.PATH_DATABASE)) as database:
        extractFeatures(database, cfg, args.overwrite)


main()
