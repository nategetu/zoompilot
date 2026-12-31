"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of zoompilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

The last speed limit sign the road camera read, small in the top right corner. It is labelled CAM
because it is only what the camera saw: Speed Limit Assist does not use it.
"""
import raylib_nb as rl

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.sunnypilot.sign_reader import SERVICE
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached

WIDTH, HEIGHT = 62, 78
MARGIN_X, MARGIN_Y = 66, 6  # clear of the confidence ball on the right edge
STALE = 3.  # s without a message


class CameraSign:
  def __init__(self):
    self._bold = gui_app.font(FontWeight.BOLD)
    self._semi = gui_app.font(FontWeight.SEMI_BOLD)
    self._alpha = FirstOrderFilter(0., 0.1, 1 / gui_app.target_fps)
    self._mph = 0

  def _text(self, font, text: str, size: int, cx: float, cy: float, color: rl.Color) -> None:
    sz = measure_text_cached(font, text, size)
    rl.draw_text_ex(font, text, rl.Vector2(cx - sz.x / 2, cy - sz.y / 2), size, 0, color)

  def draw(self, rect: rl.Rectangle, allowed: bool) -> None:
    sm = ui_state.sm
    mph = 0
    if ui_state.received_since_started(SERVICE) and not self._stale(sm):
      mph = sm[SERVICE].shownMph
    if mph:
      self._mph = mph
    alpha = self._alpha.update(bool(mph) and allowed)
    if alpha < 1e-2 or not self._mph:
      return

    white, black = rl.Color(255, 255, 255, int(235 * alpha)), rl.Color(0, 0, 0, int(255 * alpha))
    sign = rl.Rectangle(rect.x + rect.width - MARGIN_X - WIDTH, rect.y + MARGIN_Y, WIDTH, HEIGHT)
    rl.draw_rectangle_rounded(sign, 0.2, 8, white)
    rl.draw_rectangle_rounded_lines_ex(rl.Rectangle(sign.x + 3, sign.y + 3, WIDTH - 6, HEIGHT - 6), 0.16, 8, 2, black)
    cx = sign.x + WIDTH / 2
    self._text(self._semi, "LIMIT", 18, cx, sign.y + 17, black)
    self._text(self._bold, str(self._mph), 42, cx, sign.y + 48, black)
    self._text(self._semi, "CAM", 18, cx, sign.y + HEIGHT + 10, white)

  @staticmethod
  def _stale(sm) -> bool:
    return (sm.frame - sm.recv_frame[SERVICE]) / gui_app.target_fps > STALE
