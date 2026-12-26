
class TrackingFSM:
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"

    def __init__(self, lock_frames=3, lost_frames=5):
        self.state = self.SEARCH
        self.lock_frames = lock_frames
        self.lost_frames = lost_frames
        self.stable_frames = 0
        self.failed_frames = 0

    def update(
        self,
        detected=False,
        recognized=False,
        tracked=False,
        occluded=False,
    ):
        if self.state == self.SEARCH:
            if detected:
                self.state = self.LOCK
                self.stable_frames = 1

        elif self.state == self.LOCK:
            if detected:
                self.stable_frames += 1

                if self.stable_frames >= self.lock_frames:
                    self.state = self.READ
            else:
                self.state = self.SEARCH
                self.stable_frames = 0

        elif self.state == self.READ:
            if recognized:
                self.state = self.TRACK
                self.failed_frames = 0

        elif self.state == self.TRACK:
            # A fresh full detection and recognition recovers tracking.
            if detected and recognized:
                self.failed_frames = 0

            elif tracked and not occluded:
                self.failed_frames = 0

            else:
                self.failed_frames += 1

                if self.failed_frames >= self.lost_frames:
                    self.state = self.LOST
                    self.stable_frames = 0

        elif self.state == self.LOST:
            # Full detection + recognition allows immediate recovery.
            if detected and recognized:
                self.state = self.TRACK
                self.failed_frames = 0
                self.stable_frames = 0

            elif detected:
                self.state = self.LOCK
                self.stable_frames = 1
                self.failed_frames = 0

        return self.state

    def reset(self):
        self.state = self.SEARCH
        self.stable_frames = 0
        self.failed_frames = 0
