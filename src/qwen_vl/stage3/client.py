"""Stage 3 client using the same lossless shared RGB transport."""

import mmap
import selectors
import subprocess
import tempfile

from qwen_vl.eval.habitat_r2r import ModelProcess, ModelProcessError
from qwen_vl.stream.transport import RGB_BYTES


class Stage3Process(ModelProcess):
    def __init__(self, python, checkpoint, model_path):
        with tempfile.TemporaryFile(dir="/dev/shm") as buffer:
            buffer.truncate(RGB_BYTES)
            self.rgb_buffer = mmap.mmap(buffer.fileno(), RGB_BYTES)
            try:
                self.process = subprocess.Popen(
                    [str(python), "-u", "-m", "qwen_vl.stage3.server", "--checkpoint", str(checkpoint),
                     "--model-path", str(model_path), "--rgb-fd", str(buffer.fileno())],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                    pass_fds=(buffer.fileno(),))
            except BaseException:
                self.rgb_buffer.close()
                raise
        self.selector = selectors.DefaultSelector()
        self.selector.register(self.process.stdout, selectors.EVENT_READ)
        self.timeout = 600
        try:
            self.runtime = self.read()
            if self.runtime.get("status") != "ready":
                raise ModelProcessError(f"Stage 3 server did not initialize: {self.runtime}")
        except BaseException:
            self.close()
            raise

    def reset(self, uid, instruction, seed=429):
        return self.call(operation="reset", uid=uid, instruction=instruction, seed=seed)

    def action(self, uid, step, rgb, **options):
        return self.call(operation="action", uid=uid, step=step, **self.frame(rgb), **options)
