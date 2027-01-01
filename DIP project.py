"""Finds a 4-corner page and straightens it. Run alone: python perspective_correction.py  (asks for a photo)"""
from tkinter import Tk, filedialog

import cv2
import numpy as np


def arrange_points(points):
    """Order: top-left, top-right, bottom-right, bottom-left."""
    points = points.reshape(4, 2).astype('float32')
    total, diff = points.sum(axis=1), np.diff(points, axis=1)
    return np.array([points[np.argmin(total)], points[np.argmin(diff)],
                     points[np.argmax(total)], points[np.argmax(diff)]], dtype='float32')


def find_document(image, min_area=0.2):
    ratio = image.shape[0] / 500.0
    small = cv2.resize(image, (int(image.shape[1] / ratio), 500))
    if small.ndim == 3:
        small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(small, (5, 5), 0), 75, 200)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))     # close small gaps
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
        if len(approx) == 4 and cv2.contourArea(approx) > min_area * small.shape[0] * small.shape[1]:
            return approx * ratio
    return None


def apply(image, min_area=20):
    corners = find_document(image, min_area / 100)
    if corners is None:
        return image.copy(), 'Page border not found, perspective skipped'
    c = arrange_points(corners)
    tl, tr, br, bl = c
    w = max(2, int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    h = max(2, int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    target = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype='float32')
    matrix = cv2.getPerspectiveTransform(c, target)
    return cv2.warpPerspective(image, matrix, (w, h)), 'Perspective corrected'


if __name__ == '__main__':
    root = Tk()
    root.withdraw()                      # hide the empty Tk window
    root.attributes('-topmost', True)    # keep the picker in front
    path = filedialog.askopenfilename(title='Choose a photo',
                                      filetypes=[('Images', '*.jpg *.jpeg *.png *.bmp')])
    root.destroy()
    if not path:
        raise SystemExit('No photo selected')
    before = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if before is None:
        raise SystemExit('This file is not a readable image')
    after, message = apply(before)
    print(message, '| mean before:', before.mean(), 'after:', after.mean())
    for name, image in (('Before', before), ('After', after)):
        cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.imshow(name, image)
        scale = min(1, 700 / max(image.shape[:2]))
        cv2.resizeWindow(name, int(image.shape[1] * scale), int(image.shape[0] * scale))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
