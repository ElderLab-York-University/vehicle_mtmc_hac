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
from collections import defaultdict
from contextlib import closing
from itertools import batched
from pathlib import Path


DELETE_ATTRIBUTES = '''
DELETE FROM "Attributes"
USING
  "Tracklet",
  "Location",
  "Camera",
  "Video"
WHERE "Attributes"."tracklet_id" = "Tracklet"."id"
  AND "Video"."id" = "Tracklet"."video_id"
  AND "Video"."camera_id" = "Camera"."id"
  AND "Camera"."location_id" = "Location"."id"
  AND "Location"."name" = %s
'''.strip()

QUERY_VIDEOS = '''
SELECT
    "Video"."id" AS "video_id",
    "Period"."name" AS "period",
    "Video"."camera_id" AS "camera",
    "Video"."name" AS "video_name"
FROM "Video"
INNER JOIN "Period" ON "Period"."id" = "Video"."period_id"
INNER JOIN "Camera" ON "Camera"."id" = "Video"."camera_id"
INNER JOIN "Location" ON "Location"."id" = "Camera"."location_id"
WHERE "Location"."name" = %s
ORDER BY "period", "video_name", "camera"
'''.strip()

QUERY_DETECTIONS = '''
SELECT
    "Detection"."id" AS "detection_id",
    "Detection"."tracklet_id",
    ("Detection"."frame_number" - 1) AS "frame_number",
    "score",
    "category",
    "x1", "y1",
    "x2", "y2"
FROM "Detection"
INNER JOIN "Tracklet" ON "Tracklet"."id" = "Detection"."tracklet_id"
LEFT OUTER JOIN "Attributes" ON "Attributes"."tracklet_id" = "Tracklet"."id"
INNER JOIN "Video" ON "Video"."id" = "Tracklet"."video_id"
WHERE "Video"."id" = %s
  AND "Attributes"."color" IS NULL
ORDER BY "frame_number"
'''.strip()

INSERT_ATTRIBUTES = f"""
INSERT INTO "Attributes" (
    "tracklet_id",
    "appearance",
    "color",
    "type"
)
VALUES ({', '.join(['%s'] * 4)})
"""


class Attributes:
    r'''Tracklet attributes.
    '''
    def __init__(self):
        r'''Create a new set of tracklet attributes.
        '''
        self.__appearance = list()
        self.__color = list()
        self.__type = list()

    def __iadd__(self, detection):
        r'''Update tracklet attributes with data from a detection.
        '''
        self.__appearance.append(detection.appearance)
        self.__color.append(detection.attributes['color'])
        self.__type.append(detection.attributes['type'])
        return self

    @property
    def appearance(self):
        r'''Return the tracklet's appearance vector.
        '''
        return np.mean(self.__appearance, axis=0)

    @property
    def color(self):
        r'''Return the tracklet's vehicle color vector.
        '''
        return np.mean(self.__color, axis=0)

    @property
    def type(self):
        r'''Return the tracklet's vehicle type vector.
        '''
        return np.mean(self.__type, axis=0)


class AttributesBuilder:
    r'''Logic to build a collection of attribute sets.
    '''
    def __init__(self):
        r'''Create a new attribute set collector.
        '''
        self.__attributes = defaultdict(Attributes)

    def __iadd__(self, detections):
        r'''Add a new set of attributes to the collection.
        '''
        for detection in detections:
            self.__attributes[detection.tracklet_id] += detection

        return self

    def __iter__(self):
        r'''Iterate over constructed attribute sets.
        '''
        for (tracklet_id, attributes) in self.__attributes.items():
            yield (tracklet_id, attributes.appearance.tobytes(), attributes.color.tobytes(), attributes.type.tobytes())

    def __len__(self):
        r'''Return the number of attribute sets accumulated.
        '''
        return len(self.__attributes)


class AttributesExtractor:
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

    def __call__(self, frame: torch.Tensor, detections: list[Detection]):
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
    detections = defaultdict(list)
    for (id, tracklet_id, frame_number, score, category, x1, y1, x2, y2) in database.query(QUERY_DETECTIONS, (video_id,)):
        detection = Detection(id, [x1, y1, x2, y2], score, category)
        detection.tracklet_id = tracklet_id

        detections[frame_number].append(detection)

    return sorted(detections.items(), key=lambda x: x[0])


def extractFeatures(database, cfg, overwrite):
    r'''Extract appearance vector and attributes from detected vehicles, writing results to the database.
    '''
    if len(cfg.SYSTEM.GPU_IDS) == 0:
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{min(map(int, cfg.SYSTEM.GPU_IDS))}")

    path_cameras = Path(cfg.PATH_CAMERAS)

    print('Loading attribute extractor...')
    extract_attributes = AttributesExtractor(device, cfg)

    location = cfg.MOT.LOCATION

    if overwrite:
        with database.transaction() as cursor:
            cursor.execute(DELETE_ATTRIBUTES, (location,))

    path_location = path_cameras / location
    print(f'Extracting attributes from {location} videos...')

    with tqdm(database.queryAll(QUERY_VIDEOS, (location,)), position=0) as videos:
        for (video_id, period, camera, video_name) in videos:
            videos.set_description(f'{period}/{camera:02}')
            video = VideoDecoder(path_location / period / f'{camera:02}' / f'{video_name}.mp4', device=device, output_dtype=torch.float32)
            len_video = len(video)

            attributes = AttributesBuilder()
            video_detections = queryDetections(database, video_id)
            for (frame_number, detections) in tqdm(video_detections, desc=video_name, position=1, leave=False):
                if frame_number >= len_video:
                    break

                attributes += extract_attributes(video[frame_number], detections)

            with database.transaction() as cursor:
                cursor.executemany(INSERT_ATTRIBUTES, attributes)


def main():
    r'''Main entry point.
    '''
    parser = ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    cfg = get_cfg_defaults()
    cfg.merge_from_file(Path(cfg.SYSTEM.CFG_DIR) / args.config)
    cfg = expand_relative_paths(cfg)
    cfg.freeze()

    with closing(Database(cfg.PATH_DATABASE)) as database:
        extractFeatures(database, cfg, args.overwrite)


main()
