#!/bin/env python
# -*- coding: utf-8 -*-

# Copyright (C) 2026 ElderLab & authors. All rights reserved.
# Do not copy or distribute without authorization.

r'''Merge tracklets loaded into the database.

    Author: Helio Perroni Filho
'''


from config.config_tools import expand_relative_paths
from config.defaults import get_cfg_defaults

from viewsai_database import Database

import numpy as np
np.seterr(over='raise')

import shapely as sp

from tqdm import tqdm

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime
from heapq import heapify, heappop, heappush
from itertools import count, product
from pathlib import Path


# The lack of a JOIN between "Camera" and "Period" is by design. This produces
# a permutation of every possible (camera location, period) pair from the database.
QUERY_PERIODS = f'''
SELECT DISTINCT
    "Camera"."location",
    "Period"."id"
FROM
    "Camera",
    "Period"
ORDER BY
    "Camera"."location" DESC,
    "Period"."id"
'''

QUERY_TRACKLETS = f'''
SELECT
    "Tracklet"."id" AS "tracklet_id",
    "Camera"."id" AS "camera_id",
    "timestamp_begin",
    "timestamp_end",
    "Attributes"."color" AS "vehicle_color",
    "Attributes"."type" AS "vehicle_type"
FROM "Tracklet"
INNER JOIN "Attributes" ON "Attributes"."tracklet_id" = "Tracklet"."id"
INNER JOIN "Video" ON "Video"."id" = "Tracklet"."video_id"
INNER JOIN "Camera" ON "Camera"."id" = "Video"."camera_id"
INNER JOIN "Period" ON "Period"."id" = "Video"."period_id"
WHERE "Camera"."location" = %s
  AND "Period"."id" = %s
ORDER BY
    "timestamp_begin",
    "timestamp_end"
'''

QUERY_DETECTIONS = f'''
SELECT
    "Detection"."tracklet_id" AS "tracklet_id",
    "Detection"."x" AS "x",
    "Detection"."y" AS "y",
    "Detection"."timestamp"
FROM "Detection"
INNER JOIN "Tracklet" ON "Tracklet"."id" = "Detection"."tracklet_id"
INNER JOIN "Video" ON "Video"."id" = "Tracklet"."video_id"
INNER JOIN "Camera" ON "Camera"."id" = "Video"."camera_id"
INNER JOIN "Period" ON "Period"."id" = "Video"."period_id"
WHERE "Camera"."location" = %s
  AND "Period"."id" = %s
ORDER BY
    "Detection"."tracklet_id",
    "Detection"."timestamp"
'''

INSERT_TRACKS = 'INSERT INTO "Track" VALUES (%s, %s)'


class Attribute:
    r'''A tracklet appearance attribute field.
    '''
    def __set_name__(self, owner, name):
        r'''Collect the name of the field.
        '''
        self.__name = '_' + owner.__name__ + '_' + name

    def __get__(self, obj, type):
        r'''Return the attribute value.
        '''
        return getattr(obj, self.__name, None)

    def __set__(self, obj, value):
        r'''Set the attribute value, converting it from `bytes` if needed.
        '''
        if isinstance(value, bytes):
            value = np.frombuffer(value, dtype=np.float64)

        setattr(obj, self.__name, value)


class Track:
    r'''A track composed of one or more tracklets.
    '''
    def __init__(self, *tracklets):
        r'''Create a new track.
        '''
        self.tracklets = list(tracklets)

    def __iadd__(self, track):
        r'''Merge this track with another.
        '''
        self.tracklets.extend(track.tracklets)
        self.tracklets.sort(key=lambda x: x.timestamp_begin)
        return self

    def consecutive(self, track):
        r'''Return whether this track does **not** intersect in time with another.
        '''
        return (
            self.timestamp_end < track.timestamp_begin or
            track.timestamp_end < self.timestamp_begin
        )

    @staticmethod
    def loadAll(database, key, min_positions):
        r'''Load a sequence of tracks from the given period and camera.
        '''
        tracklets = list()
        for record in database.query(QUERY_TRACKLETS, key):
            tracklets.append(Tracklet(*record))

        tracklet_positions = defaultdict(list)
        for (tracklet_id, x, y, _) in database.query(QUERY_DETECTIONS, key):
            tracklet_positions[tracklet_id].append((x, y))

        tracks = list()
        for tracklet in tracklets:
            positions = tracklet_positions[tracklet.id]
            if len(positions) < min_positions:
                continue

            tracklet.positions = np.array(positions, dtype=np.float32)
            tracks.append(Track(tracklet))

        return tracks

    @property
    def timestamp_begin(self):
        r'''Return the timestamp to the start of the track.
        '''
        return self.tracklets[0].timestamp_begin

    @property
    def timestamp_end(self):
        r'''Return the timestamp to the end of the track.
        '''
        return self.tracklets[-1].timestamp_end


@dataclass
class Tracklet:
    r'''A primitive track fragment.
    '''
    id: int
    r'''The tracklet's unique ID.
    '''

    camera_id: int
    r'''Camera from which the tracklet originates.
    '''

    timestamp_begin: datetime
    r'''Timestamp to the start of the track.
    '''

    timestamp_end: datetime
    r'''Timestamp to the end of the track.
    '''

    color: Attribute = Attribute()
    r'''Vector representing the vehicle's color.
    '''

    type: Attribute = Attribute()
    r'''Vector representing the vehicle's type.
    '''

    positions: np.ndarray = field(default_factory=lambda: np.empty(0))
    r'''The trajectory covered by the tracklet.
    '''

    def consecutive(self, tracklet):
        r'''Return whether this tracklet does **not** intersect in time with another.
        '''
        return (
            self.timestamp_end < tracklet.timestamp_begin or
            tracklet.timestamp_end < self.timestamp_begin
        )

    def distance(self, tracklet):
        r'''Compute the Frechet distance to another tracklet.

            See: https://share.google/aimode/QKOeTYgHGiKEkdQBC
        '''
        return sp.distance(sp.LineString(self.positions), sp.LineString(tracklet.positions))

    def similarity(self, tracklet):
        r'''Compute the appearance similarity to another tracklet.
        '''
        return 0.5 * (float(self.color @ tracklet.color) + float(self.type @ tracklet.type))


class Similarity:
    r'''Track similarity computation.
    '''
    def __init__(self, distance_threshold, appearance_weight):
        r'''Set up the similarity operator.
        '''
        self.distance_threshold = distance_threshold
        self.appearance_weight = appearance_weight

    def __call__(self, a, b):
        r'''Compute the similarity between two tracks.
        '''
        # Consecutive tracks are not considered for similarity computation.
        if a.consecutive(b):
            return 0.0

        similarity = 0.0
        for (a_i, b_j) in product(a.tracklets, b.tracklets):
            # Consecutive tracklets are not considered for similarity computation.
            if a_i.consecutive(b_j):
                continue

            # Tracks with concurrent components from the same camera are incompatible for merging.
            if a_i.camera_id == b_j.camera_id:
                return 0.0

            d = a_i.distance(b_j)
            if d > self.distance_threshold:
                continue

            w = self.appearance_weight
            similarity = max(w * a_i.similarity(b_j) + (1.0 - w) / np.exp(d), similarity)

        return similarity


def mergeTracklets(database, cfg):
    r'''Merge tracklets from the database.
    '''
    track_id = 1
    similarity = Similarity(cfg.MTMC.MAX_DISTANCE, cfg.MTMC.APPEARANCE_WEIGHT)
    min_s = cfg.MTMC.MIN_SIMILARITY

    with database.transaction() as cursor:
        cursor.execute('TRUNCATE "Track"')

    for key in database.query(QUERY_PERIODS):
        print(f'Loading tracklets for (location, period_id) = {key}')

        tracks = Track.loadAll(database, key, cfg.MOT.MIN_FRAMES)
        n = len(tracks)

        print('Computing track similarity')

        pairings = list()
        merging = dict()

        for (i, a) in zip(count(), tqdm(tracks, desc="tracks[i]", position=0, leave=False)):
            merging[i] = a
            for (j, b) in zip(count(i + 1), tqdm(tracks[i+1:], desc="tracks[j]", position=1, leave=False)):
                # Tracks are sorted by timestamp, so if a is consecutive
                # to b every track after that will also be.
                if a.consecutive(b):
                    break

                s = similarity(a, b)
                if s < min_s:
                    continue

                pairings.append((1.0 - s, 0, i, j))

        heapify(pairings)

        revisions = [0] * n
        r_ik = 0

        print(f'Merging {len(merging)} tracks')

        while len(pairings) > 0:
            print(f'\033[K\rPairings: {len(pairings)}', end='')

            (_, r_ij, i, j) = heappop(pairings)

            # Skip this pairing if either track has been modified since it was created.
            if r_ij < max(revisions[i], revisions[j]):
                continue

            # Merge the tracks, removing the latter from the dictionary.
            a = merging[i]
            a += merging.pop(j)

            r_ik += 1
            revisions[i] = r_ik
            revisions[j] = r_ik

            for others in (range(i + 1, n), range(i - 1, -1, -1)):
                for k in others:
                    b = merging.get(k)
                    if b is None:
                        continue

                    if a.consecutive(b):
                        break

                    s = similarity(a, b)
                    if s < min_s:
                        continue

                    heappush(pairings, (1.0 - s, r_ik, i, k))

        print(f'\nInserting {len(merging)} merged tracks')

        records = list()
        for track in merging.values():
            records.extend((track_id, tracklet.id) for tracklet in track.tracklets)
            track_id += 1

        with database.transaction() as cursor:
            cursor.executemany(INSERT_TRACKS, records)


def main():
    r'''Main entry point.
    '''
    parser = ArgumentParser()
    parser.add_argument("--config", help="config yaml file")
    args = parser.parse_args()

    cfg = get_cfg_defaults()
    if args.config:
        cfg.merge_from_file(Path(cfg.SYSTEM.CFG_DIR) / args.config)
        cfg = expand_relative_paths(cfg)

    cfg.freeze()

    with closing(Database(cfg.PATH_DATABASE)) as database:
        mergeTracklets(database, cfg)


main()
