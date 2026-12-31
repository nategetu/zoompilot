"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.selfdrive.controls.lib import stop_finish as sf

NO_LEAD = NS(present=False, dRel=0.)


def plan(v0, dist=None):
  """The model's plan: an even stop dist m ahead, or its speed held."""
  v = np.full(len(sf.T_IDXS), float(v0)) if dist is None else np.maximum(v0 - v0 ** 2 / (2. * max(dist, 1e-3)) * sf.T_IDXS, 0.)
  return NS(velocity=NS(x=v.tolist()))


def run(model, v_ego, a_model, lead=NO_LEAD, active=True, ctl=None):
  ctl = ctl or sf.StopFinish()
  return ctl, [ctl.update(v_ego, lead, model, a_model, active) for _ in range(20)]


def latched():
  ctl, stop = run(plan(0.4, 0.), 0.4, -0.1)
  assert all(stop)
  return ctl


def test_holds_until_the_model_goes():
  ctl = latched()
  # the plan flickers off the stop, as it did on 13_2 of 2026-12-29: still held
  assert all(run(plan(0.4), 0.4, -0.1, ctl=ctl)[1])
  assert not ctl.update(0., NO_LEAD, plan(0.), sf.GO_ACCEL + 0.05, True)


@pytest.mark.parametrize("kwargs", [{"active": False}, {"lead": NS(present=True, dRel=8.)}, {"a_model": float("nan")}],
                         ids=["driver_or_off", "close_lead", "nan"])
def test_stands_down(kwargs):
  assert not any(run(**({"model": plan(0.4), "v_ego": 0.4, "a_model": -0.1, "ctl": latched()} | kwargs))[1])


@pytest.mark.parametrize("v_ego, a_model, model", [
  (12., -1., plan(12., 60.)), (2., -0.5, plan(2., 1.)), (0.5, 0.2, plan(0.5, 0.)), (1., -0.1, plan(1.)), (0.4, -0.1, NS(velocity=NS(x=[]))),
], ids=["at_speed", "still_rolling", "pulling_away", "creeping_on_plan", "invalid_plan"])
def test_needs_a_walk_and_a_plan_at_rest(v_ego, a_model, model):
  assert not any(run(model, v_ego, a_model)[1])


@pytest.mark.parametrize("finish", [True, False])
def test_a_creeping_car_is_stopped(finish):
  """The engine's creep adds 0.45 m/s^2 at a walk and the model's light braking loses to it."""
  ctl, v, x, a_cmd = sf.StopFinish(), 2., 0., -0.9
  for _ in range(round(12. / DT_MDL)):
    a_model = -0.12 if v < 0.9 else -0.9 * min(v / 2., 1.)
    stop = ctl.update(v, NO_LEAD, plan(v, 0.1 * v), a_model, True)
    stop = (stop and finish) or (v < 0.3 and a_model < 0.1)
    a_cmd = max(a_cmd - 1. * DT_MDL, -2.) if stop else a_model  # longcontrol's stopping ramp
    v = max(v + (a_cmd + 0.45 * float(np.interp(v, [0., 0.3, 1.5], [0., 1., 1.]))) * DT_MDL, 0.)
    x += v * DT_MDL
  assert (v == 0.) == finish
  assert (x < 7.) == finish
