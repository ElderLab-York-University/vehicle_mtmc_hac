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
from viewsai_database.tracks import Track, Tracklet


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
from itertools import count, pairwise, product
from pathlib import Path


DELETE_TRACKS = '''
DELETE FROM "Track"
USING
    "Tracklet",
    "Location",
    "Camera",
    "Video"
WHERE "Track"."tracklet_id" = "Tracklet"."id"
  AND "Video"."id" = "Tracklet"."video_id"
  AND "Video"."camera_id" = "Camera"."id"
  AND "Location"."id" = "Camera"."location_id"
  AND "Location"."name" = %s
'''.strip()

QUERY_PERIODS = f'''
SELECT DISTINCT
    "Period"."id"
FROM
    "Period"
ORDER BY
    "Period"."id"
'''

INSERT_TRACKS = 'INSERT INTO "Track" VALUES (%s, %s)'


class Similarity:
    r'''Track similarity computation.
    '''
    def __init__(self, concurrency_threshold, distance_threshold, appearance_weight):
        r'''Set up the similarity operator.
        '''
        self.concurrency_threshold = concurrency_threshold
        self.distance_threshold = distance_threshold
        self.appearance_weight = appearance_weight

    def __direction(self, tracklet):
        r'''Compute a vector representing the direction of a tracklet.
        '''
        ds = tracklet.positions[-1] - tracklet.positions[0]
        ds /= np.linalg.norm(ds)
        return ds

    def __continuation(self, a, b):
        r'''Compute the continuation score from a to b.
        '''
        jump = b.positions[0] - a.positions[-1]
        jump_norm = np.linalg.norm(jump)

        # If the jump norm is very small, the tracklets might as well be concurrent.
        if jump_norm < 1e-6:
            return 0.0

        return self.__direction(a) @ (jump / jump_norm)


    def __call__(self, a, b):
        r'''Compute the similarity between two tracks.
        '''
        # Consecutive tracks are not considered for similarity computation.
        if a.consecutive(b):
            return 0.0

        similarity = 0.0

        cameras = defaultdict(list)
        for track in (a, b):
            for tracklet in track.tracklets:
                cameras[tracklet.camera_id].append(tracklet)

        # Check if all same-camera tracklets are consecutive and pairwise progressive,
        # i.e. connecting them together doesn't imply back-tracking along the route.
        for camera in cameras.values():
            camera.sort(key=lambda x: x.timestamp_begin)
            for (i, j) in pairwise(camera):
                if not i.consecutive(j):
                    return 0.0

                if self.__continuation(i, j) <= 0.0:
                    return 0.0

        for (a_i, b_j) in product(a.tracklets, b.tracklets):
            # Tracklets must be of the same category.
            if a_i.category != b_j.category:
                return 0.0

            # Consecutive tracklets are not considered for similarity computation.
            if a_i.consecutive(b_j):
                continue

            # Tracks with concurrent components from the same camera are incompatible for merging.
            if a_i.camera_id == b_j.camera_id:
                return 0.0

            # Tracks with concurrent elements that go in different directions
            #  (over 60 degrees difference) are incompatible for merging.
            if self.__direction(a_i) @ self.__direction(b_j) < 0.5:
                return 0.0

            (d, l) = a_i.distance(b_j)
            if l < self.concurrency_threshold or d > self.distance_threshold:
                continue

            w = self.appearance_weight
            similarity = max(w * a_i.similarity(b_j) + (1.0 - w) / (1.0 + d), similarity)

        return similarity


def mergeTracklets(database, cfg):
    r'''Merge tracklets from the database.
    '''
    location = cfg.MOT.LOCATION
    similarity = Similarity(cfg.MTMC.MIN_CONCURRENCY, cfg.MTMC.MAX_DISTANCE, cfg.MTMC.APPEARANCE_WEIGHT)
    min_s = cfg.MTMC.MIN_SIMILARITY

    print(f'Deleting tracks from {location}...')
    with database.transaction() as cursor:
        cursor.execute(DELETE_TRACKS, (location,))

    for (period_id,) in database.query(QUERY_PERIODS):
        print(f'Loading tracklets for period #{period_id}')

        tracklets = Tracklet.query(database, cfg.MOT.MIN_FRAMES, location, period_id, cfg.MOT.BOUNDARIES)
        tracks = [Track(i * 1e3 + tracklet.camera_id * 1e2 + period_id, tracklet) for (i, tracklet) in enumerate(tracklets)]
        n = len(tracks)

        print(f'Computing similarity between {n} tracks')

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

        print(f'Merging {len(pairings)} pairings of {len(merging)} tracks')

        while len(pairings) > 0:
            print(f'\033[K\rPairings: {len(pairings)}', end='')

            (_, r_ij, i, j) = heappop(pairings)

            # Skip this pairing if either track has been modified since it was created.
            if r_ij < max(revisions[i], revisions[j]):
                continue

            # Merge the tracks, removing the latter from the dictionary.
            a = merging[i]
            a += merging.pop(j)
            merging[j] = a

            r_ik += 1
            revisions[i] = r_ik
            revisions[j] = r_ik

            for others in (range(i + 1, n), range(i - 1, -1, -1)):
                for k in others:
                    b = merging.get(k)
                    if a is b:
                        continue

                    if a.consecutive(b):
                        break

                    s = similarity(a, b)
                    if s < min_s:
                        continue

                    heappush(pairings, (1.0 - s, r_ik, i, k))


        merged = sorted(set(merging.values()), key=lambda x: x.timestamp_begin)

        print(f'\nInserting {len(merged)} merged tracks')

        records = list()
        for track in merged:
            records.extend((track.id, tracklet.id) for tracklet in track.tracklets)

        with database.transaction() as cursor:
            cursor.executemany(INSERT_TRACKS, records)


def main():
    r'''Main entry point.
    '''
    parser = ArgumentParser()
    parser.add_argument("config")
    args = parser.parse_args()

    cfg = get_cfg_defaults()
    cfg.merge_from_file(Path(cfg.SYSTEM.CFG_DIR) / args.config)
    cfg = expand_relative_paths(cfg)

    cfg.freeze()

    with closing(Database(cfg.PATH_DATABASE)) as database:
        mergeTracklets(database, cfg)


main()
