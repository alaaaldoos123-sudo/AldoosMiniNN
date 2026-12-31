class Config:

    enable_backprop = True

class _GradMode:

    def __init__(self, enabled: bool):
        self.enabled = bool(enabled)
        self.prev = None

    def __enter__(self):
        self.prev = Config.enable_backprop
        Config.enable_backprop = self.enabled

    def __exit__(self, exc_type, exc_val, exc_tb):
        Config.enable_backprop = self.prev

class no_grad(_GradMode):

    def __init__(self):
        super().__init__(False)
