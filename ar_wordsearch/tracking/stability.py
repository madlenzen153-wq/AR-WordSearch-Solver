
import numpy as np
from collections import Counter, deque


class CornerSmoother:
    def __init__(self, alpha=0.65):
        self.alpha = alpha
        self.value = None

    def update(self, corners):
        corners = np.asarray(corners, dtype=np.float32)

        if self.value is None:
            self.value = corners.copy()
        else:
            self.value = (
                self.alpha * corners
                + (1.0 - self.alpha) * self.value
            )

        return self.value.copy()

    def reset(self):
        self.value = None


class TemporalVoter:
    def __init__(self, window_size=5):
        self.history = deque(maxlen=window_size)

    def update(self, prediction):
        self.history.append(prediction)

        if not self.history:
            return None

        counts = Counter(self.history)
        return counts.most_common(1)[0][0]

    def reset(self):
        self.history.clear()
