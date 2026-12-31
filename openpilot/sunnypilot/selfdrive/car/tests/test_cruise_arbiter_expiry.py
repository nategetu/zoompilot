"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

The cruise arbiter when the speed limit expires (speedLimitLastValid drops, the limit reads 0).
"""
import pytest

from openpilot.common.constants import CV
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit import V_CRUISE_UNSET
from openpilot.sunnypilot.selfdrive.car.tests.test_cruise_arbiter import ButtonType, SpeedLimitAssistState, TestCruiseArbiterNonPcm as _Base, car_struct

ButtonEvent = car_struct.CarState.ButtonEvent


class TestCruiseArbiterExpiry:
  setup_method = _Base.setup_method
  MPH = _Base.MPH
  _lp, frame, press = _Base._lp, _Base.frame, _Base.press
  go_pre_active, read_prompt = _Base.go_pre_active, _Base.read_prompt

  def activate(self):
    self.go_pre_active(cluster_mph=60, limit_mph=45)
    self.press(ButtonType.decelCruise, 60, 45)
    assert self.arb.state == SpeedLimitAssistState.active
    self.frame(60, 45)
    assert self.arb.v_cap == pytest.approx(45 * self.MPH)

  def test_expiry_lifts_the_cap_and_keeps_the_setpoint(self):
    self.activate()
    before = self.v_cruise_kph
    self.frame(60, 0, has_limit=False)
    assert self.arb.v_cap == V_CRUISE_UNSET
    assert self.v_cruise_kph == before

  @pytest.mark.parametrize("button", [ButtonType.accelCruise, ButtonType.decelCruise])
  def test_press_on_the_expiry_frame_keeps_the_setpoint(self, button):
    """v_cap is still last frame's while the target already reads 0: re-anchoring to it would
    drop the set speed to the floor."""
    self.arb.op_owns_setpoint = True
    self.activate()
    before = self.v_cruise_kph
    self.frame(60, 0, has_limit=False, events=[ButtonEvent(type=button, pressed=True)])
    assert self.v_cruise_kph == before == pytest.approx(60 * CV.MPH_TO_KPH)

  def test_prompt_closes_when_its_limit_expires(self):
    self.go_pre_active(cluster_mph=60, limit_mph=45)
    self.frame(60, 0, has_limit=False)
    assert self.arb.state == SpeedLimitAssistState.inactive
    assert self.arb.v_cap == V_CRUISE_UNSET

  def test_answering_an_expired_prompt_does_nothing(self):
    self.go_pre_active(cluster_mph=60, limit_mph=45)
    before = self.v_cruise_kph
    self.frame(60, 45, events=[ButtonEvent(type=ButtonType.decelCruise, pressed=True)])
    self.frame(60, 0, has_limit=False, events=[ButtonEvent(type=ButtonType.decelCruise, pressed=False)])
    assert self.arb.state == SpeedLimitAssistState.inactive
    assert self.v_cruise_kph == before

  def test_limit_returning_while_active_is_applied(self):
    self.activate()
    self.frame(60, 0, has_limit=False)
    for _ in range(3):
      self.frame(60, 55)
    assert self.arb.v_cap <= 55 * self.MPH + 1e-3 or self.arb.state == SpeedLimitAssistState.preActive
