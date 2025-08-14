import sys
import cv2
import numpy as np
import concurrent.futures
from PyQt6.QtWidgets import (QApplication, QLabel, QWidget, QPushButton,
                             QFileDialog, QVBoxLayout, QHBoxLayout, QSlider,
                             QProgressBar, QMessageBox, QSizePolicy,
                             QScrollArea, QMainWindow, QMenu, QToolBar,
                             QStatusBar)
from PyQt6.QtGui import QPixmap, QPainter, QPen, QImage, QAction, QIcon, QColor, QCursor
from PyQt6.QtCore import Qt, QPoint, pyqtSignal, QRectF, QThread, pyqtSlot, QTimer


class MorphingAlgorithm:
    """Implementation of image morphing algorithm using line-based warping."""

    @staticmethod
    def warp_image(img, src_lines, dst_lines, t, progress_callback=None):
        """
        Warp an image based on line correspondences.
        
        Args:
            img: Source image as numpy array
            src_lines: List of source line pairs [(p1, p2), ...]
            dst_lines: List of destination line pairs [(p1, p2), ...]
            t: Morphing parameter (0 to 1)
            progress_callback: Optional callback for progress reporting
            
        Returns:
            Warped image as numpy array
        """
        if not src_lines or not dst_lines:
            return img.copy()

        height, width = img.shape[:2]
        warp_img = np.zeros_like(img)

        # Process image in chunks for better performance
        chunk_size = 100  # Process in chunks of 100 rows
        total_chunks = (height + chunk_size - 1) // chunk_size

        def process_chunk(start_y, end_y):
            chunk_result = np.zeros_like(img[start_y:end_y, :])

            # Generate coordinate grids for vectorized operation
            y_coords, x_coords = np.mgrid[start_y:end_y, 0:width]
            points = np.column_stack((x_coords.flatten(), y_coords.flatten()))

            # Calculate displacement for each point
            displacements = np.zeros((points.shape[0], 2))
            weights_sum = np.zeros(points.shape[0])

            for i in range(len(src_lines)):
                src_start, src_end = np.array(src_lines[i])
                dst_start, dst_end = np.array(dst_lines[i])

                # Interpolate line endpoints
                inter_start = (1 - t) * src_start + t * dst_start
                inter_end = (1 - t) * src_end + t * dst_end

                # Calculate line vector
                Q = inter_end - inter_start
                Q_length_squared = np.dot(Q, Q)

                if Q_length_squared < 1e-6:  # Avoid division by zero
                    continue

                src_Q = src_end - src_start
                if np.dot(src_Q, src_Q) < 1e-6:
                    continue

                # Calculate perpendicular vector
                src_perp = np.array([-src_Q[1], src_Q[0]
                                     ]) / np.linalg.norm(src_Q)

                # Calculate u and v for each point
                P_minus_start = points - inter_start
                u = np.einsum('ij,j->i', P_minus_start, Q) / Q_length_squared
                v = np.einsum('ij,j->i', P_minus_start, np.array(
                    [-Q[1], Q[0]])) / np.sqrt(Q_length_squared)

                # Calculate mapped source coordinates
                mapped = src_start + np.outer(u, src_Q) + np.outer(v, src_perp)

                # Calculate weights
                dist = np.abs(v)
                length = np.sqrt(Q_length_squared)
                a, b, p = 0.5, 1.0, 0.5  # Adjusted parameters for smoother warping
                weight = (length**p / (a + dist))**b

                # Accumulate weighted displacements
                displacements += weight[:, np.newaxis] * (mapped - points)
                weights_sum += weight

            # Apply displacements where weights are significant
            valid_indices = weights_sum > 1e-6
            if np.any(valid_indices):
                src_points = points[valid_indices] + displacements[
                    valid_indices] / weights_sum[valid_indices, np.newaxis]

                # Clip to image boundaries
                src_points = np.clip(
                    np.round(src_points).astype(int), [0, 0],
                    [width - 1, height - 1])

                # Remap to flat indices
                flat_indices = valid_indices.nonzero()[0]
                dst_y = y_coords.flatten()[flat_indices] - start_y
                dst_x = x_coords.flatten()[flat_indices]

                # Copy pixel values
                chunk_result[dst_y, dst_x] = img[src_points[:, 1],
                                                 src_points[:, 0]]

            return chunk_result

        # Process chunks in parallel
        with concurrent.futures.ThreadPoolExecutor() as executor:
            futures = []
            for i in range(0, height, chunk_size):
                end_y = min(i + chunk_size, height)
                futures.append(executor.submit(process_chunk, i, end_y))

            # Collect results
            for future in concurrent.futures.as_completed(futures):
                i = futures.index(future)
                chunk_start = i * chunk_size
                chunk_end = min(chunk_start + chunk_size, height)
                warp_img[chunk_start:chunk_end, :] = future.result()

                if progress_callback:
                    progress_callback((i + 1) / total_chunks * 100)

        return warp_img

    @staticmethod
    def blend_images(img1, img2, t):
        """Blend two images using weighted average."""
        return ((1 - t) * img1 + t * img2).astype(np.uint8)

    @staticmethod
    def morph_images(img1, img2, lines1, lines2, t, progress_callback=None):
        """
        Perform image morphing between two images.
        
        Args:
            img1, img2: Source images as numpy arrays
            lines1, lines2: Lists of line pairs for both images
            t: Morphing parameter (0 to 1)
            progress_callback: Optional callback for progress reporting
            
        Returns:
            Morphed image as numpy array
        """
        if progress_callback:
            progress_callback(0)

        # Ensure images have same dimensions
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # Resize images if needed
        if h1 != h2 or w1 != w2:
            # Resize to the larger dimensions
            new_h, new_w = max(h1, h2), max(w1, w2)
            img1 = cv2.resize(img1, (new_w, new_h),
                              interpolation=cv2.INTER_CUBIC)
            img2 = cv2.resize(img2, (new_w, new_h),
                              interpolation=cv2.INTER_CUBIC)

            # Adjust line coordinates
            if w1 != new_w or h1 != new_h:
                x_scale, y_scale = new_w / w1, new_h / h1
                lines1 = [((p1[0] * x_scale, p1[1] * y_scale),
                           (p2[0] * x_scale, p2[1] * y_scale))
                          for p1, p2 in lines1]

            if w2 != new_w or h2 != new_h:
                x_scale, y_scale = new_w / w2, new_h / h2
                lines2 = [((p1[0] * x_scale, p1[1] * y_scale),
                           (p2[0] * x_scale, p2[1] * y_scale))
                          for p1, p2 in lines2]

        # Warp both images
        if progress_callback:
            warp1 = MorphingAlgorithm.warp_image(
                img1, lines1, lines2, t, lambda p: progress_callback(p * 0.4))
            warp2 = MorphingAlgorithm.warp_image(
                img2, lines2, lines1, 1 - t,
                lambda p: progress_callback(40 + p * 0.4))
        else:
            warp1 = MorphingAlgorithm.warp_image(img1, lines1, lines2, t)
            warp2 = MorphingAlgorithm.warp_image(img2, lines2, lines1, 1 - t)

        cv2.imwrite("Warped1.jpg", warp1)
        cv2.imwrite("Warped2.jpg", warp2)
        # Blend the warped images
        blended = MorphingAlgorithm.blend_images(warp1, warp2, t)

        if progress_callback:
            progress_callback(100)

        return blended


class MorphWorker(QThread):
    """Worker thread for morphing operations to keep UI responsive."""
    progress_updated = pyqtSignal(float)
    morphing_done = pyqtSignal(np.ndarray)

    def __init__(self, img1, img2, lines1, lines2, t):
        super().__init__()
        self.img1 = img1
        self.img2 = img2
        self.lines1 = lines1
        self.lines2 = lines2
        self.t = t

    def run(self):
        # try:
        result = MorphingAlgorithm.morph_images(self.img1, self.img2,
                                                self.lines1, self.lines2,
                                                self.t,
                                                self.progress_updated.emit)
        self.morphing_done.emit(result)

    # except Exception as e:
    #     print(f"Morphing error: {str(e)}")


class LineItem:
    """A single line with start and end points."""

    def __init__(self, start, end):
        self.start = QPoint(*start) if isinstance(start, tuple) else start
        self.end = QPoint(*end) if isinstance(end, tuple) else end
        self.selected = False
        self.moving = False
        self.moving_start = True  # Whether we're moving the start point (True) or end point (False)

    def contains_point(self, point, tolerance=10):
        """Check if a point is near this line."""
        line_len = self.length()
        if line_len < 1:  # Avoid division by zero
            return False

        # Check if point is near start or end points
        if (point - self.start).manhattanLength() <= tolerance:
            self.moving_start = True
            return True

        if (point - self.end).manhattanLength() <= tolerance:
            self.moving_start = False
            return True

        # Check if point is near the line segment
        v1 = point - self.start
        v2 = self.end - self.start

        # Calculate projection
        proj_len = QPoint.dotProduct(v1, v2) / line_len
        if 0 <= proj_len <= line_len:
            # Calculate perpendicular distance
            v2_norm = v2 / line_len
            perp_dist = abs(v1.x() * (-v2_norm.y()) + v1.y() * v2_norm.x())
            return perp_dist <= tolerance

        return False

    def move_point(self, point):
        """Move the selected endpoint of the line."""
        if self.moving_start:
            self.start = point
        else:
            self.end = point

    def move_line(self, delta):
        """Move the entire line by a delta amount."""
        self.start += delta
        self.end += delta

    def length(self):
        """Calculate the length of the line."""
        return (self.end - self.start).manhattanLength()

    def to_tuple(self):
        """Convert line to tuple format."""
        return ((self.start.x(), self.start.y()), (self.end.x(), self.end.y()))


class ImageCanvas(QLabel):
    """Canvas widget for displaying and editing image with feature lines."""
    line_updated = pyqtSignal()

    def __init__(self, app):
        super().__init__()
        self.app = app
        self.pix = None
        self.image = None
        self.original_image = None
        self.scale_factor = 1.0
        self.lines = []
        self.temp_start = None
        self.selected_line_idx = -1
        self.dragging = False
        self.last_mouse_pos = None
        self.setMouseTracking(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Expanding)
        self.setStyleSheet("border: 1px solid gray;")

    def load_image(self, path):
        """Load an image from file path."""
        try:
            self.original_image = cv2.cvtColor(cv2.imread(path),
                                               cv2.COLOR_BGR2RGB)
            self.image = self.original_image.copy()
            self.redraw()
            self.setMinimumSize(400, 300)  # Set minimum size for canvas
            return True
        except Exception as e:
            QMessageBox.critical(self, "Error",
                                 f"Failed to load image: {str(e)}")
            return False

    def resizeEvent(self, event):
        """Handle resize events to scale the displayed image."""
        super().resizeEvent(event)
        if self.image is not None:
            self.scale_image_to_fit()

    def scale_image_to_fit(self):
        """Scale image to fit current widget size while maintaining aspect ratio."""
        if self.image is None:
            return

        # Get widget dimensions
        widget_width = self.width() - 2  # Account for border
        widget_height = self.height() - 2

        # Get image dimensions
        img_height, img_width = self.image.shape[:2]

        # Calculate scale factors
        width_scale = widget_width / img_width
        height_scale = widget_height / img_height

        # Use the smaller scale factor to fit image within widget
        self.scale_factor = min(width_scale, height_scale,
                                1.0)  # Cap at 1.0 to avoid upscaling

        # Store scaled image
        self.redraw()

    def get_image_coords(self, widget_x, widget_y):
        """Convert widget coordinates to image coordinates."""
        if self.image is None:
            return 0, 0

        img_height, img_width = self.image.shape[:2]
        scaled_width = img_width * self.scale_factor
        scaled_height = img_height * self.scale_factor

        # Calculate offsets to center image in widget
        offset_x = (self.width() - scaled_width) / 2
        offset_y = (self.height() - scaled_height) / 2

        # Convert widget coordinates to image coordinates
        image_x = (widget_x - offset_x) / self.scale_factor
        image_y = (widget_y - offset_y) / self.scale_factor

        return int(max(0,
                       min(img_width - 1,
                           image_x))), int(max(0, min(img_height - 1,
                                                      image_y)))

    def get_widget_coords(self, image_x, image_y):
        """Convert image coordinates to widget coordinates."""
        if self.image is None:
            return 0, 0

        img_height, img_width = self.image.shape[:2]

        # Convert image coordinates to widget coordinates
        widget_x = image_x * self.scale_factor
        widget_y = image_y * self.scale_factor

        return int(widget_x), int(widget_y)

    def redraw(self):
        """Redraw the image with all lines."""
        if self.image is None:
            return

        # Create a copy of the original image
        disp_image = self.image.copy()

        # Scale image if needed
        img_height, img_width = disp_image.shape[:2]
        scaled_width = int(img_width * self.scale_factor)
        scaled_height = int(img_height * self.scale_factor)

        if scaled_width > 0 and scaled_height > 0:  # Check for valid dimensions
            if self.scale_factor != 1.0:
                disp_image = cv2.resize(disp_image,
                                        (scaled_width, scaled_height))

            # Convert to QImage/QPixmap
            height, width, channels = disp_image.shape
            bytesPerLine = channels * width
            qimg = QImage(disp_image.data, width, height, bytesPerLine,
                          QImage.Format.Format_RGB888)
            self.pix = QPixmap.fromImage(qimg)

            # Draw lines
            painter = QPainter(self.pix)
            for i, line_item in enumerate(self.lines):
                # Convert image coordinates to widget coordinates
                start_x, start_y = self.get_widget_coords(
                    line_item.start.x(), line_item.start.y())
                end_x, end_y = self.get_widget_coords(line_item.end.x(),
                                                      line_item.end.y())

                # Adjust points to be within the scaled image
                start_point = QPoint(start_x, start_y)
                end_point = QPoint(end_x, end_y)

                # Draw line with appropriate style
                if i == self.selected_line_idx:
                    pen = QPen(Qt.GlobalColor.green, 2)
                else:
                    pen = QPen(Qt.GlobalColor.red, 2)
                painter.setPen(pen)
                painter.drawLine(start_point, end_point)

                # Draw endpoints
                painter.setPen(QPen(Qt.GlobalColor.blue, 4))
                painter.drawPoint(start_point)
                painter.drawPoint(end_point)

            # Draw temporary line while creating new line
            if self.temp_start is not None:
                painter.setPen(
                    QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.DashLine))
                temp_start_x, temp_start_y = self.get_widget_coords(
                    self.temp_start.x(), self.temp_start.y())
                temp_start_point = QPoint(temp_start_x, temp_start_y)

                # Get current mouse position
                cursor_pos = self.mapFromGlobal(QCursor.pos())
                cursor_x, cursor_y = self.get_image_coords(
                    cursor_pos.x(), cursor_pos.y())
                cursor_pos = QPoint(cursor_x, cursor_y)
                painter.drawLine(temp_start_point, cursor_pos)

            painter.end()

            # Set pixmap with correct alignment
            self.setPixmap(self.pix)

    def mousePressEvent(self, event):
        """Handle mouse press events for line creation and editing."""
        if self.image is None:
            return

        # Convert to image coordinates
        img_x, img_y = self.get_image_coords(event.position().x(),
                                             event.position().y())
        pos = QPoint(img_x, img_y)

        if event.button() == Qt.MouseButton.LeftButton:
            # Check if we're clicking on an existing line
            for i, line_item in enumerate(self.lines):
                if line_item.contains_point(pos):
                    self.selected_line_idx = i
                    self.dragging = True
                    self.last_mouse_pos = pos
                    self.redraw()
                    return

            # If not on an existing line, create a new line
            if self.temp_start is None:
                self.temp_start = pos
            else:
                end = pos
                # Create a LineItem
                new_line = LineItem(self.temp_start, end)
                self.lines.append(new_line)
                self.temp_start = None
                self.line_updated.emit()
                self.redraw()

        elif event.button() == Qt.MouseButton.RightButton:
            # Check if we're right-clicking an existing line
            for i, line_item in enumerate(self.lines):
                if line_item.contains_point(pos):
                    # Create a context menu
                    menu = QMenu(self)
                    delete_action = menu.addAction("Delete Line")
                    action = menu.exec(event.globalPosition().toPoint())

                    if action == delete_action:
                        del self.lines[i]
                        if self.selected_line_idx == i:
                            self.selected_line_idx = -1
                        elif self.selected_line_idx > i:
                            self.selected_line_idx -= 1
                        self.line_updated.emit()
                        self.redraw()
                    return

    def mouseMoveEvent(self, event):
        """Handle mouse move events for line dragging."""
        if self.image is None:
            return

        # Convert to image coordinates
        img_x, img_y = self.get_image_coords(event.position().x(),
                                             event.position().y())
        pos = QPoint(img_x, img_y)

        if self.dragging and self.selected_line_idx >= 0:
            line_item = self.lines[self.selected_line_idx]
            line_item.move_point(pos)
            self.line_updated.emit()
            self.redraw()

        # Update temp line drawing
        if self.temp_start is not None:
            self.redraw()

    def mouseReleaseEvent(self, event):
        """Handle mouse release events."""
        if event.button() == Qt.MouseButton.LeftButton:
            self.dragging = False

    def get_lines_as_tuples(self):
        """Return list of lines as tuples for algorithm use."""
        return [line.to_tuple() for line in self.lines]

    def clear_lines(self):
        """Clear all lines from the canvas."""
        self.lines = []
        self.selected_line_idx = -1
        self.temp_start = None
        self.redraw()


class MorphApp(QMainWindow):
    """Main application window for image morphing."""

    def __init__(self):
        super().__init__()
        self.setup_ui()

    def setup_ui(self):
        """Set up the user interface."""
        self.setWindowTitle("Advanced Image Morphing")
        self.resize(1200, 800)

        # Central widget and main layout
        central_widget = QWidget()
        main_layout = QVBoxLayout(central_widget)

        # Create scroll areas for image canvases
        self.image1_scroll = QScrollArea()
        self.image1_scroll.setWidgetResizable(True)
        self.image1_canvas = ImageCanvas(self)
        self.image1_scroll.setWidget(self.image1_canvas)

        self.image2_scroll = QScrollArea()
        self.image2_scroll.setWidgetResizable(True)
        self.image2_canvas = ImageCanvas(self)
        self.image2_scroll.setWidget(self.image2_canvas)

        # Create scroll area for result
        self.result_scroll = QScrollArea()
        self.result_scroll.setWidgetResizable(True)
        self.result_label = QLabel("Morph result will be shown here.")
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setMinimumSize(400, 300)
        self.result_label.setStyleSheet("border: 1px solid gray;")
        self.result_scroll.setWidget(self.result_label)

        # Create toolbar
        toolbar = QToolBar("Main Toolbar")
        self.addToolBar(toolbar)

        # Add actions to toolbar
        self.load_action1 = QAction("Load Image 1", self)
        self.load_action1.triggered.connect(
            lambda: self.load_image(self.image1_canvas))
        toolbar.addAction(self.load_action1)

        self.load_action2 = QAction("Load Image 2", self)
        self.load_action2.triggered.connect(
            lambda: self.load_image(self.image2_canvas))
        toolbar.addAction(self.load_action2)

        self.reset_action = QAction("Reset Lines", self)
        self.reset_action.triggered.connect(self.reset_lines)
        toolbar.addAction(self.reset_action)

        self.save_action = QAction("Save Morph", self)
        self.save_action.triggered.connect(self.save_morph)
        toolbar.addAction(self.save_action)

        # Create canvases layout
        canvases_layout = QHBoxLayout()
        canvases_layout.addWidget(self.image1_scroll)
        canvases_layout.addWidget(self.image2_scroll)
        main_layout.addLayout(canvases_layout)

        # Create slider layout
        slider_layout = QVBoxLayout()
        slider_label = QLabel("Morph Parameter (t):")
        slider_layout.addWidget(slider_label)

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(50)
        self.slider.valueChanged.connect(self.update_morph)
        slider_layout.addWidget(self.slider)

        # Create progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        slider_layout.addWidget(self.progress_bar)

        main_layout.addLayout(slider_layout)
        main_layout.addWidget(self.result_scroll)

        # Set central widget
        self.setCentralWidget(central_widget)

        # Create status bar
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)

        # Initialize morph worker
        self.morph_worker = None

        # Connect signals with debouncing
        self.morph_timer = QTimer()
        self.morph_timer.setSingleShot(True)
        self.morph_timer.timeout.connect(self.trigger_morph_update)

        # Use valueChanged for slider preview, but only trigger morph on release
        self.slider.sliderReleased.connect(self.queue_morph_update)
        self.image1_canvas.line_updated.connect(self.queue_morph_update)
        self.image2_canvas.line_updated.connect(self.queue_morph_update)

    def queue_morph_update(self):
        """Queue a morph update after a short delay to prevent rapid updates."""
        self.morph_timer.start(300)  # 300ms delay

    def trigger_morph_update(self):
        """Trigger the actual morph update."""
        self.update_morph()

    def load_image(self, canvas):
        """Load an image into the specified canvas."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if path:
            success = canvas.load_image(path)
            if success:
                self.statusBar.showMessage(f"Loaded {path}", 3000)
                # Check if we need to update correspondence lines
                if (canvas == self.image1_canvas and self.image2_canvas.image is not None) or \
                   (canvas == self.image2_canvas and self.image1_canvas.image is not None):
                    # Reset lines when loading a new image
                    self.reset_lines()

    def reset_lines(self):
        """Reset all feature lines on both canvases."""
        self.image1_canvas.clear_lines()
        self.image2_canvas.clear_lines()

        # Add default boundary lines
        if self.image1_canvas.image is not None and self.image2_canvas.image is not None:
            h1, w1 = self.image1_canvas.image.shape[:2]
            h2, w2 = self.image2_canvas.image.shape[:2]

            # Add boundary lines
            corners1 = [(0, 0), (w1 - 1, 0), (w1 - 1, h1 - 1), (0, h1 - 1)]
            corners2 = [(0, 0), (w2 - 1, 0), (w2 - 1, h2 - 1), (0, h2 - 1)]

            for i in range(4):
                start_idx = i
                end_idx = (i + 1) % 4
                self.image1_canvas.lines.append(
                    LineItem(corners1[start_idx], corners1[end_idx]))
                self.image2_canvas.lines.append(
                    LineItem(corners2[start_idx], corners2[end_idx]))

            # Update displays
            self.image1_canvas.redraw()
            self.image2_canvas.redraw()
            self.update_morph()

    def update_morph(self):
        """Update the morphed image based on current slider value."""
        # Check if morphing is already in progress

        if self.morph_worker is not None and self.morph_worker.isRunning():
            self.statusBar.showMessage("Morphing in progress, please wait...",
                                       3000)
            return  # Exit the method if morphing is still running

        if self.image1_canvas.image is None or self.image2_canvas.image is None:
            self.statusBar.showMessage("Please load both images first", 3000)
            return

        lines1 = self.image1_canvas.get_lines_as_tuples()
        lines2 = self.image2_canvas.get_lines_as_tuples()

        if len(lines1) != len(lines2):
            self.statusBar.showMessage(
                "Error: Number of lines must match in both images", 3000)
            return

        if not lines1:  # If no lines, just blend the images
            self.statusBar.showMessage(
                "No feature lines defined, please add corresponding lines",
                3000)
            return

        t = self.slider.value() / 100.0

        # Start morphing in a separate thread
        if self.morph_worker is not None and self.morph_worker.isRunning():
            self.morph_worker.terminate()
            self.morph_worker.wait()

        self.progress_bar.setValue(0)
        self.morph_worker = MorphWorker(self.image1_canvas.image,
                                        self.image2_canvas.image, lines1,
                                        lines2, t)

        self.morph_worker.progress_updated.connect(self.update_progress)
        self.morph_worker.morphing_done.connect(self.display_morph_result)
        self.morph_worker.start()

        self.statusBar.showMessage(f"Morphing in progress (t = {t:.2f})...")

    def update_progress(self, value):
        """Update progress bar value."""
        self.progress_bar.setValue(int(value))

    def display_morph_result(self, result_image):
        """Display the morphed image result."""
        height, width, channels = result_image.shape
        bytes_per_line = channels * width
        q_img = QImage(result_image.data, width, height, bytes_per_line,
                       QImage.Format.Format_RGB888)
        self.result_label.setPixmap(QPixmap.fromImage(q_img))
        self.statusBar.showMessage("Morphing completed", 3000)

    def save_morph(self):
        """Save the current morphed image."""
        if not self.result_label.pixmap():
            self.statusBar.showMessage("No morph result to save", 3000)
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Save Morphed Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp)")

        if path:
            self.result_label.pixmap().save(path)
            self.statusBar.showMessage(f"Saved morph to {path}", 3000)

    def suggest_matches(self):
        """Suggest feature line matches between images using basic heuristics."""
        if self.image1_canvas.image is None or self.image2_canvas.image is None:
            self.statusBar.showMessage("Please load both images first", 3000)
            return

        # For now, just add diagonal lines as demonstration
        self.reset_lines()

        # Add diagonal lines
        h1, w1 = self.image1_canvas.image.shape[:2]
        h2, w2 = self.image2_canvas.image.shape[:2]

        # Add diagonal lines
        self.image1_canvas.lines.append(LineItem((0, 0), (w1 - 1, h1 - 1)))
        self.image2_canvas.lines.append(LineItem((0, 0), (w2 - 1, h2 - 1)))

        self.image1_canvas.lines.append(LineItem((w1 - 1, 0), (0, h1 - 1)))
        self.image2_canvas.lines.append(LineItem((w2 - 1, 0), (0, h2 - 1)))

        # Update displays
        self.image1_canvas.redraw()
        self.image2_canvas.redraw()
        self.update_morph()

        self.statusBar.showMessage("Added suggested feature lines", 3000)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MorphApp()
    window.show()
    sys.exit(app.exec())
