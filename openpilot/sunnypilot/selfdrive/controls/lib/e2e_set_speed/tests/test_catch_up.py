"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Catch-up on Aggressive: the gate, and the real planner closing on a lead that then brakes.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from opendbc.car.mazda.interface import CarInterface
from opendbc.car.mazda.values import CAR
from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.controls.radard import KalmanParams, Track
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.test.longitudinal_maneuvers.maneuver import Maneuver
from openpilot.sunnypilot.selfdrive.controls.lib.e2e_set_speed.approach import approach_accel
from openpilot.sunnypilot.selfdrive.controls.lib.e2e_set_speed.catch_up import CATCH_UP_APPROACH_X, CATCH_UP_RISE_JERK, CatchUp

P = log.LongitudinalPersonality
ACTUATOR_TAU = 0.5  # s
MPH = CV.MPH_TO_MS


def fitted_model(d_rel, v_ego, v_lead):
  """The driving model's acceleration behind a lead (docs/zoompilot/e2e-lead-gap.md): blind to the gap."""
  return float(np.clip(0.088 + 0.0004 * d_rel - 0.0031 * v_ego + 0.11 * (v_lead - v_ego), -3., 1.))


def blind_model(d_rel, v_ego, v_lead):
  """Never brakes: the lead MPC has to handle every slowdown."""
  return 0.


class CatchUpManeuver(Maneuver):
  """Maneuver with a Mazda on its closest gap, a driving model of its own and an actuator lag."""
  def __init__(self, *args, model=fitted_model, catch_up=True, **kwargs):
    super().__init__(*args, lead_relevancy=True, **kwargs)
    self.model, self.catch_up, self.a_act = model, catch_up, 0.
    self.caught = []

  def _make_messages(self, i):
    msgs = super()._make_messages(i)
    md, v = msgs['modelV2'], float(self.v_ego[i])
    md.velocity.x = [v] * ModelConstants.IDX_N
    md.orientationRate.z = [0.] * ModelConstants.IDX_N
    md.action.desiredAcceleration = self.model(float(self.x_lead[i] - self.x_ego[i]), v, float(self.v_lead[i]))
    msgs['carStateSP'].zoompilot.stockGapBars = 1
    msgs['carState'].aEgo = self.a_act
    return msgs

  def _step(self, i):
    self.planner.update(self._make_messages(i))
    self.caught.append(self.planner.catch_up.x)
    self.a_act += DT_MDL / ACTUATOR_TAU * (float(self.planner.output_a_target) - self.a_act)
    self.v_ego[i + 1] = max(self.v_ego[i] + self.a_act * DT_MDL, 0.)
    self.a_ego[i + 1] = self.planner.output_a_target
    self.x_ego[i + 1] = self.x_ego[i] + self.v_ego[i + 1] * DT_MDL

  def run(self):
    CP = CarInterface.get_non_essential_params(CAR.MAZDA_CX5_2022)
    CP.openpilotLongitudinalControl = True
    params = Params()
    params.put_bool("ExperimentalModeSetSpeed", True, block=True)
    self.planner = LongitudinalPlanner(CP, CarInterface.get_non_essential_params_sp(CP, CAR.MAZDA_CX5_2022), init_v=self.v_ego[0])
    if not self.catch_up:
      self.planner.catch_up.update = lambda *a: 0.  # ty: ignore[invalid-assignment]
    self.track = Track(0, float(self.v_lead[0]), KalmanParams(DT_MDL))
    for i in range(len(self.t) - 1):
      self._step(i)
    n = len(self.t)
    self.gap = self.x_lead[:n] - self.x_ego
    return self


def behind(v_mph, extra, decel=0., brake_at=8., v_end=0., duration=45., over=5., **kwargs):
  """A lead at v_mph with the car `extra` m past the closest gap; it brakes at brake_at, if decel."""
  v = v_mph * MPH
  t_stop = brake_at + ((v - v_end) / decel if decel else 1.)
  return CatchUpManeuver("", duration, initial_speed=v, initial_distance_lead=4. + 1.05 * v + extra,
                         breakpoints=[0., brake_at, t_stop, duration], speed_lead_values=[v, v] + ([v_end] * 2 if decel else [v] * 2),
                         cruise_values=[v + over * MPH] * 4, personality=int(P.aggressive), **kwargs).run()


def time_to(m, extra):
  v = m.v_lead[0]
  near = np.flatnonzero(m.gap < 4. + 1.05 * v + extra)
  return m.t[near[0]] if len(near) else np.inf


@pytest.mark.parametrize("v_mph", [30, 40, 55])
def test_closes_the_gap_sooner_and_settles_the_same(v_mph):
  on, off = (behind(v_mph, 30., duration=60., catch_up=c) for c in (True, False))
  # the lead MPC paces the close from here; what the catch-up takes out is the slow start
  assert time_to(on, 10.) < time_to(off, 10.) - 1.
  assert on.gap.min() > off.gap.min() - 1.5
  assert np.diff(on.a_ego[2:]).max() / DT_MDL <= CATCH_UP_RISE_JERK + 0.05
  assert on.v_ego.max() <= v_mph * MPH + 5. * MPH + 0.1  # the set speed holds


@pytest.mark.parametrize("model", [fitted_model, blind_model])
@pytest.mark.parametrize("decel", [1.5, 3., 5.])
@pytest.mark.parametrize("v_mph", [30, 45, 65])
def test_a_lead_braking_mid_catch_up(v_mph, decel, model):
  """Braking to a stop at the worst moment: no contact, and no harder than the car can brake."""
  on, off = (behind(v_mph, 25., decel=decel, brake_at=7., model=model, catch_up=c) for c in (True, False))
  assert max(on.caught) > 0.5
  assert on.gap.min() > 2.5
  assert on.gap.min() > off.gap.min() - 1.
  assert on.a_ego.min() > off.a_ego.min() - 0.6


def lead(**kwargs):
  return SimpleNamespace(**({"present": True, "radar": True, "modelProb": 0.9, "dRel": 70., "vLead": 18., "aLeadK": 0.} | kwargs))


def settle(ld, personality=P.aggressive, v_ego=18., frames=40):
  c = CatchUp(DT_MDL)
  for _ in range(frames):
    c.update(ld, v_ego, 1.0, personality)
  return c.x


def test_on_well_behind_a_lead_on_aggressive():
  assert settle(lead()) == pytest.approx(1.)


@pytest.mark.parametrize("change", [{"present": False}, {"radar": False}, {"modelProb": 0.3}, {"dRel": 25.}, {"aLeadK": -0.7},
                                    {"vLead": 5.}, {"dRel": float("nan")}])
def test_needs_every_condition(change):
  assert settle(lead(**change)) == 0.


@pytest.mark.parametrize("personality", [P.standard, P.relaxed])
def test_only_on_aggressive(personality):
  assert settle(lead(), personality) == 0.


def test_a_flickering_lead_does_not_step_the_pace():
  c, xs = CatchUp(DT_MDL), []
  for i in range(200):
    xs.append(c.update(lead(present=i % 7 < 4), 18., 1.0, P.aggressive))
  assert np.abs(np.diff(xs)).max() <= 2. * DT_MDL + 1e-9


def test_the_pace_doubles():
  v = 18.
  assert approach_accel(v, v + 2., P.aggressive, CATCH_UP_APPROACH_X) == pytest.approx(2. * approach_accel(v, v + 2., P.aggressive))
