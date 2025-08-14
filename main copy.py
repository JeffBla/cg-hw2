import sys
import cv2
import numpy as np
from PyQt6.QtWidgets import (QApplication, QLabel, QWidget, QPushButton,
                             QFileDialog, QVBoxLayout, QHBoxLayout, QSlider)
from PyQt6.QtGui import QPixmap, QPainter, QPen, QImage
from PyQt6.QtCore import Qt, QPoint


def warp_image(img, src_lines, dst_lines, t):
    height, width = img.shape[:2]
    warp_img = np.zeros_like(img)

    for y in range(height):
        for x in range(width):
            displacement = np.zeros(2)
            weight_sum = 0
            P = np.array([x, y])
            for i in range(len(src_lines)):
                src_start, src_end = np.array(src_lines[i])
                dst_start, dst_end = np.array(dst_lines[i])
                inter_start = (1 - t) * src_start + t * dst_start
                inter_end = (1 - t) * src_end + t * dst_end
                Q = inter_end - inter_start
                Q_length_squared = np.dot(Q, Q)
                if Q_length_squared == 0:
                    u = v = 0
                else:
                    u = np.dot(P - inter_start, Q) / Q_length_squared
                    v = np.dot(P - inter_start, np.array(
                        [-Q[1], Q[0]])) / np.sqrt(Q_length_squared)
                src_Q = src_end - src_start
                if np.dot(src_Q, src_Q) == 0:
                    continue
                src_perp = np.array([-src_Q[1], src_Q[0]
                                     ]) / np.linalg.norm(src_Q)
                mapped = src_start + u * src_Q + v * src_perp
                dist = abs(v)
                length = np.sqrt(Q_length_squared)
                a, b, p = 1.0, 2.0, 0.0
                weight = (length**p / (a + dist))**b
                displacement += weight * (mapped - P)
                weight_sum += weight

            if weight_sum > 0:
                src_point = np.clip(
                    np.round(P + displacement / weight_sum).astype(int),
                    [0, 0], [width - 1, height - 1])
                warp_img[y, x] = img[src_point[1], src_point[0]]
    return warp_img


class ImageCanvas(QLabel):

    def __init__(self):
        super().__init__()
        self.pix = None
        self.image = None
        self.lines = []
        self.temp_start = None

    def load_image(self, path):
        self.image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        self.redraw()

    def redraw(self):
        if self.image is None:
            return
        height, width, _ = self.image.shape
        qimg = QImage(self.image.data, width, height, width * 3,
                      QImage.Format.Format_RGB888)
        self.pix = QPixmap.fromImage(qimg)
        self.setPixmap(self.pix)
        self.update()

    def mousePressEvent(self, event):
        if event.button(
        ) == Qt.MouseButton.LeftButton and self.image is not None:
            pos = event.position().toPoint()
            if self.temp_start is None:
                self.temp_start = (pos.x(), pos.y())
            else:
                end = (pos.x(), pos.y())
                self.lines.append((self.temp_start, end))
                self.temp_start = None
                self.draw_lines()

    def draw_lines(self):
        if not self.pix:
            return
        painter = QPainter(self.pix)
        pen = QPen(Qt.GlobalColor.red, 2)
        painter.setPen(pen)
        for line in self.lines:
            p1 = QPoint(*line[0])
            p2 = QPoint(*line[1])
            painter.drawLine(p1, p2)
        painter.end()
        self.setPixmap(self.pix)


class MorphApp(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Image Morphing (PyQt6)")
        self.image1 = ImageCanvas()
        self.image2 = ImageCanvas()
        self.result = QLabel("Morph result will be shown here.")

        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 100)
        self.slider.setValue(50)
        self.slider.valueChanged.connect(self.update_morph)

        self.load_btn1 = QPushButton("Load Image 1")
        self.load_btn2 = QPushButton("Load Image 2")
        self.reset_btn = QPushButton("Reset Lines")

        self.load_btn1.clicked.connect(lambda: self.load_image(self.image1))
        self.load_btn2.clicked.connect(lambda: self.load_image(self.image2))
        self.reset_btn.clicked.connect(self.reset_lines)

        btns = QHBoxLayout()
        btns.addWidget(self.load_btn1)
        btns.addWidget(self.load_btn2)
        btns.addWidget(self.reset_btn)

        canvases = QHBoxLayout()
        canvases.addWidget(self.image1)
        canvases.addWidget(self.image2)

        layout = QVBoxLayout()
        layout.addLayout(btns)
        layout.addLayout(canvases)
        layout.addWidget(QLabel("Morph Slider (Alpha / t):"))
        layout.addWidget(self.slider)
        layout.addWidget(self.result)

        self.setLayout(layout)

    def load_image(self, canvas):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if path:
            canvas.load_image(path)

    def reset_lines(self):
        self.image1.lines.clear()
        self.image2.lines.clear()
        self.image1.redraw()
        self.image2.redraw()

    def update_morph(self):
        if self.image1.image is None or self.image2.image is None:
            return

        if len(self.image1.lines) != len(self.image2.lines):
            self.result.setText("Error: Unequal number of lines.")
            return

        t = self.slider.value() / 100
        lines1 = self.image1.lines
        lines2 = self.image2.lines
        img1 = self.image1.image
        img2 = self.image2.image

        warp1 = warp_image(img1, lines1, lines2, t)
        warp2 = warp_image(img2, lines2, lines1, 1 - t)
        blended = ((1 - t) * warp1 + t * warp2).astype(np.uint8)

        height, width, _ = blended.shape
        qimg = QImage(blended.data, width, height, width * 3,
                      QImage.Format.Format_RGB888)
        self.result.setPixmap(QPixmap.fromImage(qimg))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MorphApp()
    window.resize(1200, 800)
    window.show()
    sys.exit(app.exec())
