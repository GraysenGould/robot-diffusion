import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2
import numpy as np
import pygame


class Viewer:
    def __init__(self, title="camera", max_width=1280):
        pygame.init()
        pygame.display.set_caption(title)
        self.max_width = max_width
        self.screen = None

    def show(self, bgr: np.ndarray, lines=()):
        img = bgr
        if img.shape[1] > self.max_width:
            s = self.max_width / img.shape[1]
            img = cv2.resize(img, (self.max_width, int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        else:
            img = img.copy()
        for i, txt in enumerate(lines):
            y = 24 + 22 * i
            cv2.putText(img, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(img, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        h, w = img.shape[:2]
        if self.screen is None or self.screen.get_size() != (w, h):
            self.screen = pygame.display.set_mode((w, h))
        surf = pygame.image.frombuffer(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).tobytes(), (w, h), "RGB")
        self.screen.blit(surf, (0, 0))
        pygame.display.flip()
        keys = []
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                keys.append("q")
            elif e.type == pygame.KEYDOWN:
                keys.append({pygame.K_SPACE: " ", pygame.K_RETURN: "enter", pygame.K_ESCAPE: "q"}.get(e.key, e.unicode))
        return keys

    def close(self):
        pygame.quit()
