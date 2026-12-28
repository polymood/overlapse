"""Zoomable picture with handles, frames and circles drawn on top. All positions are in picture pixels."""
import math

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QGraphicsItem, QGraphicsScene, QGraphicsView

from ..rendering.cutouts import Cut
from .style import ACCENT, DARK, GOOD

LARGEST_ZOOM = 24.0
HANDLE_REACH = 14           # screen px within which a click takes hold of a corner
CLICK_SLACK = 5             # screen px the pointer may move during a click
FREEHAND_STEP = 3           # screen px between the points of a line drawn by hand
SCENE_MARGIN = 4            # room around the picture, in picture sizes, so any spot can stay under the pointer
SHADOW = QColor(0, 0, 0, 150)


def to_qimage(array):
    """RGB or RGBA uint8 array -> QImage that owns its pixels."""
    array = np.ascontiguousarray(array)
    height, width, channels = array.shape
    kind = QImage.Format_RGBA8888 if channels == 4 else QImage.Format_RGB888
    return QImage(array.data, width, height, width * channels, kind).copy()


def _polygon(points):
    return QPolygonF([QPointF(*map(float, point)) for point in points])


class PictureItem(QGraphicsItem):
    """Draws only the visible part, from a pre-shrunk copy when zoomed out, so huge pictures stay smooth."""

    def __init__(self, array):
        super().__init__()
        self.height, self.width = array.shape[:2]
        self.levels = [to_qimage(array)]                # each half the size of the one before
        while max(array.shape[:2]) > 900 and min(array.shape[:2]) > 8:
            array = cv2.resize(array, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
            self.levels.append(to_qimage(array))
        self.setFlag(QGraphicsItem.ItemUsesExtendedStyleOption)

    def boundingRect(self):
        return QRectF(0, 0, self.width, self.height)

    def paint(self, painter, option, widget=None):
        zoom = max(abs(painter.worldTransform().m11()), 1e-6)
        level = min(len(self.levels) - 1, max(0, math.floor(-math.log2(zoom) + .15)))
        image = self.levels[level]
        visible = option.exposedRect.adjusted(-2, -2, 2, 2).intersected(self.boundingRect())
        across, down = image.width() / self.width, image.height() / self.height
        painter.setRenderHint(QPainter.SmoothPixmapTransform, zoom < 3)
        painter.drawImage(visible, image, QRectF(visible.x() * across, visible.y() * down,
                                                 visible.width() * across, visible.height() * down))


class Canvas(QGraphicsView):
    clicked = Signal(float, float)
    box_drawn = Signal(object)                  # four corners, (4, 2)
    shape_drawn = Signal(object)                # corners of a polygon, (n, 2)
    corner_moved = Signal(int, float, float)
    dragged = Signal(float, float, bool)        # dx, dy, finished

    CURSORS = {"look": Qt.OpenHandCursor, "move": Qt.SizeAllCursor}

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.NoAnchor)        # zoom() keeps the right spot in place itself
        self.setResizeAnchor(QGraphicsView.AnchorViewCenter)
        self.setFrameShape(QGraphicsView.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setAccessibleName("Picture")
        self.setMouseTracking(True)

        self.picture = None
        self.mode = "look"                      # look, point, box, ellipse, polygon, freehand or move
        self.box_axes = np.eye(2)               # directions boxes are aligned to, one per row
        self.corners, self.curve = None, None
        self.frames, self.circles = [], []
        self.backdrop, self.checkered = QColor(DARK), False

        self._pressed_at = self._last_pointer = None
        self._held_corner = None
        self._box = None                        # (start, end) while drawing
        self._points = []                       # corners so far while drawing a polygon or by hand
        self._fitted = True                     # keep fitting the picture when the window changes size
        self._last_zoom = None                  # (pointer, spot under it, view transform afterwards)

    # ================================================================ content
    def show_picture(self, array, keep_view=False):
        """keep_view: stay at the same zoom and place, if the size is still the same."""
        height, width = array.shape[:2]
        same_size = self.picture is not None and (self.picture.width, self.picture.height) == (width, height)
        self.scene().clear()
        self.picture = PictureItem(array)
        self.scene().addItem(self.picture)
        if not (keep_view and same_size):
            margin = max(array.shape) * SCENE_MARGIN
            self.scene().setSceneRect(QRectF(-margin, -margin, width + 2 * margin, height + 2 * margin))
            self.fit()
        self.viewport().update()

    def set_backdrop(self, colour=DARK, checkered=False):
        """What shows around and through the picture."""
        self.backdrop, self.checkered = QColor(colour), checkered

    def set_overlay(self, corners=None, curve=None, frames=(), circles=()):
        """corners: 4 draggable points. curve: outline really used. frames: (points, label). circles: (x, y, radius)."""
        self.corners = None if corners is None else [QPointF(*map(float, corner)) for corner in corners]
        self.curve = None if curve is None else _polygon(curve)
        self.frames = [(_polygon(points), text) for points, text in frames]
        self.circles = list(circles)
        self.viewport().update()

    def set_mode(self, mode, box_axes=None):
        if mode != self.mode:
            self._points = []
        self.mode, self._box = mode, None
        self.box_axes = np.eye(2) if box_axes is None else box_axes
        self.viewport().setCursor(self.CURSORS.get(mode, Qt.CrossCursor))
        self.viewport().update()

    # ================================================================ view
    def fit(self):
        if self.picture:
            self._fitted = True
            rim = self.picture.width * .015
            self.fitInView(self.picture.boundingRect().adjusted(-rim, -rim, rim, rim), Qt.KeepAspectRatio)

    def show_actual_pixels(self):
        self._fitted = False
        middle = self.mapToScene(self.viewport().rect().center())
        self.resetTransform()
        self.centerOn(middle)

    def zoom(self, factor, pointer=None):
        """Zoom, keeping the spot under the pointer in place (middle of the view if no pointer is given)."""
        if not self.picture:
            return
        view = self.viewport().rect()
        pointer = QPointF(view.center()) if pointer is None else pointer
        now = self.transform().m11()
        # A third of "fits the view" is small enough, and leaves the scene's margin wider than the view
        smallest = max(view.width(), view.height()) / max(self.picture.width, self.picture.height) / 3
        wanted = min(max(now * factor, min(smallest, now)), max(LARGEST_ZOOM, now))
        if wanted == now:
            return
        self._fitted = False

        # Scroll bars move in whole pixels. While the pointer rests, aim for the same spot so that never adds up.
        transform = self.viewportTransform()
        if self._last_zoom and self._last_zoom[0] == pointer and self._last_zoom[2] == transform:
            spot = self._last_zoom[1]
        else:
            spot = transform.inverted()[0].map(pointer)
        self.scale(wanted / now, wanted / now)
        self._scroll(self.viewportTransform().map(spot) - pointer)
        self._last_zoom = pointer, spot, self.viewportTransform()

    def _scroll(self, by):
        across, down = self.horizontalScrollBar(), self.verticalScrollBar()
        across.setValue(across.value() + round(by.x()))
        down.setValue(down.value() + round(by.y()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fitted:
            self.fit()

    def wheelEvent(self, event):
        self.zoom(1.0015 ** event.angleDelta().y(), event.position())

    # ================================================================ mouse
    def _corner_at(self, pointer):
        for number, corner in enumerate(self.corners or []):
            off = self.mapFromScene(corner) - pointer
            if math.hypot(off.x(), off.y()) < HANDLE_REACH:
                return number
        return None

    def mousePressEvent(self, event):
        pointer = event.position().toPoint()
        self._pressed_at = self._last_pointer = pointer
        self._held_corner = None
        if event.button() == Qt.LeftButton and self.mode == "look":
            self._held_corner = self._corner_at(pointer)
        elif event.button() == Qt.LeftButton and self.mode == "freehand":
            self._points = [self.mapToScene(pointer)]
        elif event.button() == Qt.LeftButton and self.mode in ("box", "ellipse"):
            self._box = self.mapToScene(pointer), self.mapToScene(pointer)
        if self.mode == "look" and self._held_corner is None:
            self.viewport().setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        pointer = event.position().toPoint()
        if self._pressed_at is None:
            if self.mode == "look":
                over_corner = self._corner_at(pointer) is not None
                self.viewport().setCursor(Qt.PointingHandCursor if over_corner else Qt.OpenHandCursor)
            elif self._points:                          # the next side of a polygon follows the pointer
                self._last_pointer = pointer
                self.viewport().update()
            return
        moved, self._last_pointer = pointer - self._last_pointer, pointer
        if self._held_corner is not None:
            self.corners[self._held_corner] = self.mapToScene(pointer)
            self.curve = None
            self.viewport().update()
        elif self._box:
            self._box = self._box[0], self.mapToScene(pointer)
            if event.modifiers() & Qt.ShiftModifier:
                self._box = self._box[0], self._with_equal_sides(*self._box)
            self.viewport().update()
        elif self.mode == "freehand" and self._points:
            if (pointer - self.mapFromScene(self._points[-1])).manhattanLength() >= FREEHAND_STEP:
                self._points.append(self.mapToScene(pointer))
                self.viewport().update()
        elif self.mode == "move" and event.buttons() & Qt.LeftButton:
            zoom = self.transform().m11()
            self.dragged.emit(moved.x() / zoom, moved.y() / zoom, False)
        else:
            self._fitted = False
            self._scroll(-moved)

    def mouseReleaseEvent(self, event):
        if self._pressed_at is None:
            return
        pointer = event.position().toPoint()
        was_click = (pointer - self._pressed_at).manhattanLength() < CLICK_SLACK
        held, box, self._pressed_at, self._held_corner = self._held_corner, self._box, None, None
        box_corners = self._box_corners() if box else None
        self.set_mode(self.mode, self.box_axes)
        if held is not None:
            self.corner_moved.emit(held, self.corners[held].x(), self.corners[held].y())
        elif box:
            if not was_click:
                self.box_drawn.emit(box_corners)
        elif self.mode == "freehand" and self._points:
            self.finish_shape()
        elif self.mode == "polygon" and was_click and event.button() == Qt.LeftButton and self.picture:
            start = self.mapFromScene(self._points[0]) if self._points else None
            if len(self._points) > 2 and (pointer - start).manhattanLength() < HANDLE_REACH:
                self.finish_shape()
            else:
                self._points.append(self.mapToScene(pointer))
                self.setFocus()
                self.viewport().update()
        elif self.mode == "move":
            self.dragged.emit(0, 0, True)
        elif self.mode == "point" and was_click and event.button() == Qt.LeftButton and self.picture:
            spot = self.mapToScene(pointer)
            if 0 <= spot.x() < self.picture.width and 0 <= spot.y() < self.picture.height:
                self.clicked.emit(spot.x(), spot.y())

    def mouseDoubleClickEvent(self, event):
        if self.mode == "polygon":
            self.finish_shape()
        else:
            super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event):
        """While drawing a polygon: Enter closes it, Backspace takes back a corner, Escape drops it."""
        if not self._points or event.key() not in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Backspace, Qt.Key_Escape):
            super().keyPressEvent(event)
        elif event.key() == Qt.Key_Backspace:
            self._points.pop()
        elif event.key() == Qt.Key_Escape:
            self._points = []
        else:
            self.finish_shape()
        self.viewport().update()

    def finish_shape(self):
        points, self._points = np.float32([[p.x(), p.y()] for p in self._points]), []
        if self.mode == "freehand" and len(points) > 2:         # corners that make no visible difference can go
            points = cv2.approxPolyDP(points[:, None], .7 / self.transform().m11(), True)[:, 0]
        if len(points) > 2:
            self.shape_drawn.emit(points)
        self.viewport().update()

    def _with_equal_sides(self, start, end):
        """End of a box from `start` that is as wide as high."""
        away = np.array([end.x() - start.x(), end.y() - start.y()])
        sides = np.linalg.solve(self.box_axes.T, away)
        sides = np.where(sides < 0, -1, 1) * np.abs(sides).max()
        return start + QPointF(*(sides @ self.box_axes))

    def _box_corners(self):
        """Clockwise from the corner nearest to the start of both axes."""
        start, end = (np.array([p.x(), p.y()]) for p in self._box)
        across, down = self.box_axes
        width, height = np.linalg.solve(np.c_[across, down], end - start)
        origin = start + min(width, 0) * across + min(height, 0) * down
        across, down = abs(width) * across, abs(height) * down
        return np.array([origin, origin + across, origin + across + down, origin + down])

    # ================================================================ painting
    def drawBackground(self, painter, rect):
        painter.fillRect(rect, self.backdrop)
        if self.picture and self.checkered:
            painter.save()
            painter.resetTransform()
            area = self.mapFromScene(self.picture.boundingRect()).boundingRect()
            painter.fillRect(area, QBrush(self._checker_pattern()))
            painter.restore()

    @staticmethod
    def _checker_pattern(square=12):
        tile = QPixmap(2 * square, 2 * square)
        tile.fill(QColor("#ffffff"))
        painter = QPainter(tile)
        for corner in (0, square):
            painter.fillRect(corner, corner, square, square, QColor("#d5d5d5"))
        painter.end()
        return tile

    def drawForeground(self, painter, rect):
        """Lines keep the same width at any zoom, so everything is drawn in screen pixels."""
        if not self.picture:
            return
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.Antialiasing)
        for points, text in self.frames:
            outline = self._draw_polygon(painter, points, GOOD)
            if text:
                self._draw_tag(painter, outline.boundingRect().topLeft().toPoint(), text)
        for x, y, radius in self.circles:
            self._draw_circle(painter, x, y, radius)
        if self.curve:
            self._draw_polygon(painter, self.curve, ACCENT)
        elif self.corners:
            self._draw_polygon(painter, self.corners, ACCENT, dashed=True)
        for number, corner in enumerate(self.corners or []):
            painter.setPen(QPen(QColor(0, 0, 0, 180), 1.5))
            painter.setBrush(QColor(ACCENT if number else "white"))         # white marks the top left of the result
            painter.drawEllipse(QPointF(self.mapFromScene(corner)), 7, 7)
        if self._box:
            corners = self._box_corners()
            if self.mode == "ellipse" and np.ptp(corners, 0).min() > 0:
                corners = Cut("ellipse", True, corners).outline()
            self._draw_polygon(painter, _polygon(corners), GOOD, dashed=True)
        if self._points:
            self._draw_open_shape(painter)
        painter.restore()

    def _draw_polygon(self, painter, points, colour, dashed=False):
        on_screen = QPolygonF([QPointF(self.mapFromScene(point)) for point in points])
        painter.setBrush(Qt.NoBrush)
        for pen in (QPen(SHADOW, 4), QPen(QColor(colour), 2, Qt.DashLine if dashed else Qt.SolidLine)):
            painter.setPen(pen)
            painter.drawPolygon(on_screen)
        return on_screen

    def _draw_open_shape(self, painter):
        points = [QPointF(self.mapFromScene(point)) for point in self._points]
        line = points + [QPointF(self._last_pointer)] if self.mode == "polygon" and self._last_pointer else points
        painter.setBrush(Qt.NoBrush)
        for pen in (QPen(SHADOW, 4), QPen(QColor(GOOD), 2)):
            painter.setPen(pen)
            painter.drawPolyline(QPolygonF(line))
        if self.mode == "polygon":
            painter.setPen(QPen(QColor(0, 0, 0, 180), 1.5))
            for number, point in enumerate(points):
                painter.setBrush(QColor(GOOD if number else "white"))       # clicking the white one closes the shape
                painter.drawEllipse(point, 5, 5)

    def _draw_circle(self, painter, x, y, radius):
        centre, radius = QPointF(self.mapFromScene(QPointF(x, y))), radius * self.transform().m11()
        painter.setBrush(Qt.NoBrush)
        for pen in (QPen(SHADOW, 4), QPen(QColor(ACCENT), 2)):
            painter.setPen(pen)
            painter.drawEllipse(centre, radius, radius)

    @staticmethod
    def _draw_tag(painter, top_left, text):
        box = painter.fontMetrics().boundingRect(text).adjusted(-6, -3, 6, 3)
        box.moveTopLeft(top_left)
        painter.fillRect(box, QColor(0, 0, 0, 170))
        painter.setPen(QColor("white"))
        painter.drawText(box, Qt.AlignCenter, text)
