"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

A map limit is held for MAP_LIMIT_HOLD_DIST after the map stops giving one, then forgotten.
"""
import time
from types import SimpleNamespace

import pytest

from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.common import OffsetType, Policy
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_resolver import MAP_LIMIT_HOLD_DIST, SpeedLimitResolver

V = 20.
MPH35 = 35 * CV.MPH_TO_MS
MPH55 = 55 * CV.MPH_TO_MS


class TestSpeedLimitExpiry(OpenpilotTestCase):
  def setup_method(self):
    self.resolver = SpeedLimitResolver()
    self.resolver._gps_location_service = 'gpsLocation'
    self.resolver.policy = Policy.car_state_priority
    self.resolver.frame = 1  # keep the values set here until the next params read
    self.resolver.offset_type = OffsetType.off

  def step(self, map_limit=0., car_limit=0., v=V, dist=0.):
    for _ in range(max(1, round(dist / (v * DT_MDL)) if v else round(dist))):
      self.resolver.frame = 1
      self.resolver.policy = Policy.car_state_priority
      self.resolver.update(v, {
        'carStateSP': SimpleNamespace(speedLimit=car_limit),
        'gpsLocation': SimpleNamespace(unixTimestampMillis=time.monotonic() * 1e3),
        'liveMapDataSP': SimpleNamespace(speedLimit=map_limit, speedLimitValid=map_limit > 0., speedLimitAhead=0.,
                                         speedLimitAheadValid=False, speedLimitAheadDistance=0.),
      })

  def test_short_gap_keeps_the_limit(self):
    self.step(MPH55)
    self.step(dist=MAP_LIMIT_HOLD_DIST - 10.)
    assert self.resolver.speed_limit_last == pytest.approx(MPH55)
    assert self.resolver.speed_limit_last_valid

  def test_long_gap_forgets_the_limit(self):
    self.step(MPH55)
    self.step(dist=MAP_LIMIT_HOLD_DIST + 10.)
    assert not self.resolver.speed_limit_last_valid
    assert self.resolver.speed_limit_final_last == 0.

  def test_standstill_does_not_expire(self):
    self.step(MPH55)
    self.step(v=0., dist=20 * 120)  # frames: two minutes at a light
    assert self.resolver.speed_limit_last_valid

  def test_new_limit_restarts_the_distance(self):
    self.step(MPH55)
    self.step(dist=MAP_LIMIT_HOLD_DIST - 20.)
    self.step(MPH35)
    self.step(dist=MAP_LIMIT_HOLD_DIST - 20.)
    assert self.resolver.speed_limit_last == pytest.approx(MPH35)

  def test_limit_returns_after_expiry(self):
    self.step(MPH55)
    self.step(dist=MAP_LIMIT_HOLD_DIST + 10.)
    self.step(MPH35)
    assert self.resolver.speed_limit_valid
    assert self.resolver.speed_limit_final_last == pytest.approx(MPH35)

  def test_car_limit_is_unaffected(self):
    # the car decides when its own sign clears, so its limit is held as before
    self.step(car_limit=MPH55)
    self.step(dist=MAP_LIMIT_HOLD_DIST * 3)
    assert self.resolver.speed_limit_last == pytest.approx(MPH55)
