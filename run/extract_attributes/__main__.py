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
from torchcodec.decoders import VideoDecoder

from tqdm import tqdm
from yacs.config import CfgNode

from argparse import ArgumentParser
from contextlib import closing
from itertools import batched
from pathlib import Path


QUERY_VIDEOS = """
SELECT
    Video.`id` AS `video_id`,
    Camera.`location` AS `location`,
    Period.`name` AS `period`,
    Video.`camera_id` AS `camera`,
    Video.`name` AS `video_name`
FROM Video
INNER JOIN Camera ON Camera.`id` = Video.`camera_id`
INNER JOIN Period ON Period.`id` = Video.`period_id`
ORDER BY `location`, `period`, `camera`, `video_name`
""".strip()


QUERY_VIDEO_COUNT = "SELECT COUNT(*) FROM Video"


QUERY_DETECTIONS = """
SELECT
    Detection.`id` AS `detection_id`,
    (Detection.`frame_number` - 1) AS `frame_number`,
    `score`,
    `category`,
    `x1`, `y1`,
    `x2`, `y2`
FROM Detection
INNER JOIN Tracklet ON Tracklet.`id` = Detection.`track_id`
INNER JOIN Video ON Video.`id` = Tracklet.`video_id`
WHERE Video.`id` = %s
ORDER BY `frame_number`
""".strip()

INSERT_ATTRIBUTES = f"""
INSERT INTO `Attributes` (
  `detection_id`,
  `appearance`,
  `color`,
  `type`
)
VALUES ({', '.join(['%s'] * 4)})
"""


class AttributeExtractor:
    r'''Extract static attributes and re-ID features for detections.
    '''
    def __init__(self, device: torch.device, cfg: CfgNode):
        r'''Create a new attribute extractor.
        '''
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
            device,
            FeatureExtractor,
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


    def extract(self, frame: torch.Tensor, detections: list[Detection]):
        r'''Extract static attributes for detections in a BGR uint8 image.
        '''
        boxes = [detection.corners for detection in detections]
        features = self.reid_extractor(frame, boxes).cpu()

        attributes = self.attribute_extractor(frame, boxes, features)

        for index, detection in enumerate(detections):
            detection.appearance = features[index].numpy(force=True)
            detection.attributes = {name: values[index] for name, values in attributes.items()}

        return detections


def queryDetections(database, video_id):
    r'''Return the detection bounding boxes in a particular video frame, along with their ID's.
    '''
    current_frame = 0
    detections = list()
    for (id, frame_number, score, category, x1, y1, x2, y2) in database.query(QUERY_DETECTIONS, (video_id,), buffered=True):
        if frame_number != current_frame:
            yield (current_frame, detections)
            current_frame = frame_number
            detections = list()

        detections.append(Detection(id, [x1, y1, x2, y2], score, category))

    yield (current_frame, detections)


def saveCrop(detection, frame):
    (x, y, w, h) = detection.tlwh
    x1 = int(x)
    y1 = int(y)
    x2 = int(x + w)
    y2 = int(y + h)

    cv.imwrite(f'{detection.id}.png', frame[y1:y2, x1:x2])


def extractFeatures(database, cfg):
    r'''Extract appearance vector and attributes from detected vehicles, writing results to the database.
    '''
    if len(cfg.SYSTEM.GPU_IDS) == 0:
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{min(map(int, cfg.SYSTEM.GPU_IDS))}")

    path_cameras = Path(cfg.PATH_CAMERAS)

    print('Loading attribute extractor...')
    attributes = AttributeExtractor(device, cfg)

    with database.transaction() as cursor:
        cursor.execute('TRUNCATE `Attributes`')

    print('Querying database...')
    (len_videos,) = database.queryone(QUERY_VIDEO_COUNT)
    for (video_id, location, period, camera, video_name) in tqdm(database.query(QUERY_VIDEOS, buffered=True), total=len_videos, desc='Videos', position=0):
        with database.transaction() as cursor:
            video = VideoDecoder(path_cameras / location / period / f'{camera:02}' / f'{video_name}.mp4', device=device, output_dtype=torch.float32)
            len_video = len(video)

            records = list()
            with tqdm(total=len_video, desc=video_name, position=1, leave=False) as video_bar:
                for (frame_number, detections) in queryDetections(database, video_id):
                    video_bar.n = min(frame_number, len_video)
                    video_bar.refresh()

                    if frame_number >= len_video:
                        break

                    if not detections:
                        continue

                    attributes.extract(video[frame_number], detections)

                    for detection in detections:
                        vehicle_appearance = detection.appearance.tobytes()
                        vehicle_color = detection.attributes['color'].tobytes()
                        vehicle_type = detection.attributes['type'].tobytes()
                        records.append((detection.id, vehicle_appearance, vehicle_color, vehicle_type))


            with tqdm(total=len(records), desc='Committing...', position=1, leave=False) as commit_bar:
                for batch in batched(records, 1000):
                    cursor.executemany(INSERT_ATTRIBUTES, batch)
                    commit_bar.update(len(batch))


def main():
    r'''Main entry point.
    '''
    parser = ArgumentParser()
    parser.add_argument("--config", help="config yaml file", default='extract_attributes.yaml')
    args = parser.parse_args()

    cfg = get_cfg_defaults()
    cfg.merge_from_file(Path(cfg.SYSTEM.CFG_DIR) / args.config)
    cfg = expand_relative_paths(cfg)
    cfg.freeze()

    with closing(Database(cfg.PATH_DATABASE)) as database:
        extractFeatures(database, cfg)


main()
