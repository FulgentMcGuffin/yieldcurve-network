"""The "Evo: Cov(t)" tab: a stress trajectory with a date scrubber.

Two of the four stress series become the axes; the points are joined in time
order, stressed windows are ringed, and a slider walks a cursor along the path.
The slider moves a single artist rather than re-rendering -- rebuilding the
figure on every tick makes a scrub feel broken.

Selection is bidirectional: the slider moves the cursor, and clicking a point
moves the slider. Both funnel through ``_select_index`` so the two controls
cannot drift apart.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import polars as pl
from matplotlib.backends.backend_qt5agg import FigureCanvas
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ycn.analysis.mln_evolution import STRESS_SERIES, STRESS_THRESHOLD
from ycn.analysis.mln_evolution_viz import TrajectoryPlot, render_stress_trajectory
from ycn.gui.styles import TEXT, TEXT_MUTED

DEFAULT_X = "avg_abs_corr"
DEFAULT_Y = "corr_variance"


class StressTrajectoryTab(QFrame):
    """Axis pickers, the trajectory canvas, and the date slider."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Canvas")
        self._stress = pl.DataFrame()
        self._dates: list = []
        self._plot: TrajectoryPlot | None = None
        self._canvas: FigureCanvas | None = None
        self._syncing = False
        # Last valid axis indices, so a collision can be resolved by swapping.
        self._previous: dict[str, int] = {"x": 0, "y": 1}
        # Only the first ``set_result`` picks the default axis pair; a later
        # one (e.g. switching the NS/Neural-HJM source picker) must leave
        # whatever axes the user already chose alone.
        self._axes_initialized = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)

        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.cmb_x = self._picker(controls, "X axis", "x")
        self.cmb_y = self._picker(controls, "Y axis", "y")
        self._controls = controls
        controls.addStretch(1)
        self.lbl_warning = QLabel("")
        self.lbl_warning.setStyleSheet(f"color: {TEXT_MUTED};")
        controls.addWidget(self.lbl_warning)
        outer.addLayout(controls)

        self._holder = QWidget()
        self._holder_layout = QVBoxLayout(self._holder)
        self._holder_layout.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._holder, stretch=1)

        scrub = QHBoxLayout()
        scrub.setSpacing(8)
        caption = QLabel("Date:")
        caption.setStyleSheet(f"color: {TEXT_MUTED};")
        caption.setToolTip("Drag the slider, or click a point on the chart")
        scrub.addWidget(caption)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self._on_slider)
        scrub.addWidget(self.slider, stretch=1)
        self.lbl_date = QLabel("—")
        self.lbl_date.setMinimumWidth(160)
        self.lbl_date.setStyleSheet(f"color: {TEXT}; font-weight: 600;")
        scrub.addWidget(self.lbl_date)
        outer.addLayout(scrub)

        self.set_placeholder(
            "The stress trajectory will appear here after the evolution runs."
        )

    def add_toolbar_widget(self, widget: QWidget) -> None:
        """Insert an extra control into the axis-picker row, before the stretch.

        Lets ``MainWindow`` drop the residual-source picker in here without
        knowing this row's exact item order.
        """
        self._controls.insertWidget(self._controls.count() - 2, widget)

    def _picker(self, row: QHBoxLayout, title: str, role: str) -> QComboBox:
        label = QLabel(f"{title}:")
        label.setStyleSheet(f"color: {TEXT_MUTED};")
        row.addWidget(label)
        combo = QComboBox()
        combo.setMinimumWidth(230)
        for column, display in STRESS_SERIES.items():
            combo.addItem(display, column)
        combo.currentIndexChanged.connect(
            lambda _index, which=role: self._on_axis_changed(which)
        )
        row.addWidget(combo)
        return combo

    # ------------------------------------------------------------- content
    def _clear_holder(self) -> None:
        while self._holder_layout.count():
            widget = self._holder_layout.takeAt(0).widget()
            if isinstance(widget, FigureCanvas) and widget.figure:
                plt.close(widget.figure)
            if widget:
                widget.deleteLater()
        self._canvas = None
        self._plot = None

    def set_placeholder(self, message: str) -> None:
        self._clear_holder()
        label = QLabel(message)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 14px; background: transparent;"
        )
        label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._holder_layout.addWidget(label)
        self.slider.setEnabled(False)
        self.lbl_date.setText("—")

    def set_result(self, stress: pl.DataFrame) -> None:
        """Adopt a new stress frame and draw the default axis pair."""
        self._stress = stress.sort("date_end") if not stress.is_empty() else stress
        self._dates = (
            self._stress.get_column("date_end").to_list()
            if not self._stress.is_empty()
            else []
        )

        if not self._axes_initialized:
            self._syncing = True
            x_index = self.cmb_x.findData(DEFAULT_X)
            y_index = self.cmb_y.findData(DEFAULT_Y)
            self.cmb_x.setCurrentIndex(max(x_index, 0))
            self.cmb_y.setCurrentIndex(max(y_index, 0))
            self._syncing = False
            self._remember_axes()
            self._axes_initialized = True

        self.slider.blockSignals(True)
        self.slider.setMaximum(max(len(self._dates) - 1, 0))
        self.slider.setValue(0)
        self.slider.setEnabled(len(self._dates) > 1)
        self.slider.blockSignals(False)
        self._redraw()

    @property
    def stress(self) -> pl.DataFrame:
        return self._stress

    def _on_axis_changed(self, role: str) -> None:
        """Redraw, swapping the other axis if the two would collide.

        The two axes may not carry the same series. Rather than letting the
        user select that and then blanking the plot -- which leaves the tab
        dead and reads as a broken slider -- picking the series already on the
        other axis swaps them, so the pair is always valid.
        """
        if self._syncing:
            return
        changed = self.cmb_x if role == "x" else self.cmb_y
        other = self.cmb_y if role == "x" else self.cmb_x
        if changed.currentData() == other.currentData():
            self._syncing = True
            other.setCurrentIndex(self._previous[role])
            self._syncing = False
        self._remember_axes()
        self._redraw()

    def _remember_axes(self) -> None:
        self._previous = {
            "x": self.cmb_x.currentIndex(),
            "y": self.cmb_y.currentIndex(),
        }

    def _on_slider(self, value: int) -> None:
        if self._plot is None or not self._dates:
            return
        index = max(0, min(value, len(self._dates) - 1))
        self._plot.set_highlight(index)
        self.lbl_date.setText(str(self._dates[index]))

    def _select_index(self, index: int) -> None:
        """Move the selection to ``index`` from either direction.

        Driving the slider is what moves the cursor, so a canvas click sets the
        slider and lets its signal do the rest -- the two controls can never
        disagree. When the value is already there the signal will not fire, so
        the highlight is refreshed directly.
        """
        if self.slider.value() == index:
            self._on_slider(index)
        else:
            self.slider.setValue(index)

    def _on_canvas_click(self, event) -> None:
        """Jump the scrubber to the trajectory point nearest the click."""
        if self._plot is None or not self._dates:
            return
        index = self._plot.index_at(event)
        if index is None:
            return
        self._select_index(index)

    def _redraw(self) -> None:
        if self._stress.is_empty():
            return
        x_column = self.cmb_x.currentData()
        y_column = self.cmb_y.currentData()
        if x_column == y_column:
            # The spec forbids it and the plot would be a diagonal line.
            self.lbl_warning.setText("Pick two different series.")
            self.set_placeholder("The x and y axes must use different stress series.")
            return
        self.lbl_warning.setText("")

        plot = render_stress_trajectory(self._stress, x_column, y_column)
        self._clear_holder()
        if isinstance(plot, TrajectoryPlot):
            self._plot = plot
            figure = plot.figure
        else:
            figure = plot
        self._canvas = FigureCanvas(figure)
        self._canvas.setStyleSheet("background-color: transparent;")
        self._canvas.setToolTip("Click a point to jump the date scrubber to it")
        self._canvas.mpl_connect("button_press_event", self._on_canvas_click)
        self._holder_layout.addWidget(self._canvas)
        self._canvas.draw()

        # Re-arm the scrubber. A redraw can follow ``set_placeholder`` -- which
        # disables it -- so leaving this to ``set_result`` alone would strand
        # the slider dead after the user briefly picked the same series twice.
        self.slider.setEnabled(self._plot is not None and len(self._dates) > 1)

        stressed = (
            self._stress.filter(pl.col("stress_pct") > STRESS_THRESHOLD).height
            if "stress_pct" in self._stress.columns
            else 0
        )
        if stressed == 0:
            self.lbl_warning.setText("No window exceeds the stress threshold.")
        self._on_slider(self.slider.value())
