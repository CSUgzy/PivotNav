"""Single-session JSON-lines model subprocess with lossless RGB transport."""
import argparse
import contextlib
import json
import mmap
import os
from pathlib import Path
import sys
from qwen_vl.stream.transport import RGB_BYTES, decode_rgb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model-path")
    p.add_argument("--rgb-fd", type=int)
    p.add_argument("--fast-inference", action="store_true")
    p.add_argument("--frame-selector", choices=("checkpoint", "s8n", "query", "shuffled"), default="checkpoint")
    p.add_argument("--report-frames", action="store_true")
    args = p.parse_args()
    with contextlib.ExitStack() as resources:
        shared_rgb = None
        if args.rgb_fd is not None:
            try:
                shared_rgb = resources.enter_context(mmap.mmap(args.rgb_fd, RGB_BYTES, access=mmap.ACCESS_READ))
            finally:
                os.close(args.rgb_fd)
        serve(args, shared_rgb)


def serve(args, shared_rgb):
    if args.fast_inference:
        extension = Path(sys.prefix) / "opt" / "causal-conv1d"
        if extension.is_dir():
            sys.path.insert(0, str(extension))
    protocol_stdout = sys.stdout
    # Library progress/diagnostics must never corrupt the protocol stream.
    with contextlib.redirect_stdout(sys.stderr):
        from qwen_vl.runtime import load_checkpoint
        from qwen_vl.stream.session import StreamSession
        import torch

        model, serializer = load_checkpoint(args.checkpoint, args.model_path)
        session = StreamSession(model, serializer, fast=args.fast_inference,
                                frame_selector=args.frame_selector, report_frames=args.report_frames)
    import platform
    import transformers
    import importlib.metadata
    runtime = dict(status="ready", python=platform.python_version(), torch=torch.__version__,
                   transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                   capability=torch.cuda.get_device_capability(),
                   flash_attn=importlib.metadata.version("flash-attn"),
                   fla=importlib.metadata.version("flash-linear-attention"),
                   output_mode=serializer.mode, memory_mode=model.navigation_config["memory"]["mode"],
                   cuda_runtime=torch.version.cuda,
                   allocator_config=os.environ.get("PYTORCH_ALLOC_CONF", os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")),
                   torch_threads=torch.get_num_threads(),
                   dependencies={name: importlib.metadata.version(name) for name in
                                 ("numpy", "pillow", "tokenizers", "fla-core", "triton")})
    # Record the exact checkpoint policy and memory contract in every journal.
    runtime.update(serializer=serializer.metadata()["serializer"],
                   episodic=model.memory_spec.to_dict())
    if session.frame_selection["gamma"] or args.frame_selector != "checkpoint" or args.report_frames:
        runtime["frame_selection"] = session.frame_selection
    if args.fast_inference:
        from transformers.models.qwen3_5 import modeling_qwen3_5

        fused_conv = modeling_qwen3_5.causal_conv1d_fn is not None
        runtime.update(fast_inference=True,
                       causal_conv1d=importlib.metadata.version("causal-conv1d") if fused_conv else None)
    protocol_stdout.write(json.dumps(runtime) + "\n")
    protocol_stdout.flush()
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if request["operation"] == "reset":
                    torch.cuda.reset_peak_memory_stats()
                    session.reset(request["episode_uid"], request["instruction"])
                    response = {"status": "ok"}
                elif request["operation"] in ("snapshot", "restore"):
                    uid, name = request["episode_uid"], request["name"]
                    if request["operation"] == "snapshot":
                        session.snapshot(uid, name)
                    else:
                        session.restore(uid, request["step_id"], name)
                    response = {"status": "ok"}
                elif request["operation"] == "dagger_commit":
                    response = session.dagger_commit(request["episode_uid"], request["step_id"],
                                                     request["executed_action"])
                elif request["operation"] in ("observe", "advance", "probe", "dagger_step", "dagger_propose"):
                    uid, step = request["episode_uid"], request["step_id"]
                    note = request.get("note")
                    with decode_rgb(request, shared_rgb) as rgb:
                        if request["operation"] == "advance":
                            response = session.advance(uid, step, rgb, request["executed_action"], note=note)
                        elif request["operation"] == "dagger_step":
                            response = session.dagger_step(uid, step, rgb, request["expert_action"],
                                                           request["takeover_active"])
                        elif request["operation"] == "dagger_propose":
                            response = session.dagger_propose(uid, step, rgb)
                        elif request["operation"] == "probe":
                            response = session.probe(uid, step, rgb, note=note,
                                                     include_logits=request.get("include_logits", False),
                                                     include_greedy=request.get("include_greedy", False))
                            response["status"] = "ok"
                        else:
                            response = session.observe(uid, step, rgb, note=note)
                        response = {
                            **response,
                            "peak_allocated_gib": torch.cuda.max_memory_allocated()
                            / 2**30,
                        }
                else:
                    raise ValueError("Unknown operation")
        except Exception as exc:
            # CUDA/runtime failures cannot be repaired by simply resetting a session.
            fatal = isinstance(exc, (torch.OutOfMemoryError, RuntimeError))
            response = {"status": "fatal" if fatal else "failure", "error": f"{type(exc).__name__}: {exc}"}
        protocol_stdout.write(json.dumps(response) + "\n")
        protocol_stdout.flush()


if __name__ == "__main__":
    main()
