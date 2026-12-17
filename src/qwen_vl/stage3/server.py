"""Independent JSON-lines Stage 3 model process."""

import argparse
from contextlib import ExitStack, redirect_stdout
import json
import mmap
import os
import sys

from qwen_vl.stream.transport import RGB_BYTES, decode_rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--rgb-fd", type=int, required=True)
    args = parser.parse_args()

    with ExitStack() as stack:
        try:
            rgb = stack.enter_context(mmap.mmap(args.rgb_fd, RGB_BYTES, access=mmap.ACCESS_READ))
        finally:
            os.close(args.rgb_fd)
        protocol = sys.stdout
        with redirect_stdout(sys.stderr):
            import torch
            from qwen_vl.runtime import load_checkpoint
            from qwen_vl.stage3.session import Stage3Session

            model, serializer = load_checkpoint(args.checkpoint, args.model_path)
            session = Stage3Session(model, serializer)

        def send(status, **response):
            print(json.dumps(dict(status=status, **response), allow_nan=False), file=protocol, flush=True)

        send("ready", gpu=torch.cuda.get_device_name(), capacity_bytes=torch.cuda.get_device_properties(0).total_memory)
        for line in sys.stdin:
            try:
                with redirect_stdout(sys.stderr):
                    request = json.loads(line)
                    operation = request.pop("operation")
                    uid = request.pop("uid", None)
                    response = {}
                    if operation == "reset":
                        torch.cuda.reset_peak_memory_stats()
                        session.reset(uid, **request)
                    elif operation == "action":
                        with decode_rgb(request, rgb) as frame:
                            request.pop("rgb_shared", None)
                            response = session.action(uid, request.pop("step"), frame, **request)
                    elif operation == "reference_scores":
                        with decode_rgb(request, rgb) as frame:
                            response = session.probe(uid, request["step"], frame, include_greedy=True)
                    elif operation == "snapshot":
                        response = session.save_anchor(uid)
                    elif operation == "rewind":
                        response = session.rewind(uid, **request)
                    elif operation == "digest":
                        response = dict(digest=session.state_digest(uid), step=session.next_step)
                    elif operation == "memory":
                        response = dict(allocated=torch.cuda.max_memory_allocated(),
                                        reserved=torch.cuda.max_memory_reserved())
                    else:
                        raise ValueError(f"Unknown Stage 3 operation: {operation}")
                send("ok", **response)
            except Exception as exc:
                send("fatal", error=f"{type(exc).__name__}: {exc}")
                raise


if __name__ == "__main__":
    main()
