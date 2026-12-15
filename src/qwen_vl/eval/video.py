"""First-person video and per-frame diagnostics for Habitat rollouts."""

import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from qwen_vl.contracts import ACTIONS, HABITAT_IDS


class EpisodeVideo:
    FPS = 8
    SIZE = (640, 560)
    ACTION_NAMES = dict(zip(HABITAT_IDS, ACTIONS))

    def __init__(self, directory, dataset, episode):
        from imageio_ffmpeg import get_ffmpeg_exe

        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.dataset = dataset
        self.episode_id = str(episode.episode_id)
        self.scene = Path(episode.scene_id).stem
        self.instruction = ' '.join(episode.instruction.instruction_text.split())
        self.output = directory / f'{dataset}_{self.episode_id}.mp4'
        self.temporary = self.output.with_suffix('.part.mp4')
        self.frames = []
        self.image = None
        self.encoder = subprocess.Popen(
            [get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y',
             '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size',
             f'{self.SIZE[0]}x{self.SIZE[1]}', '-framerate', str(self.FPS), '-i', '-',
             '-an', '-c:v', 'libx264', '-threads', '1', '-preset', 'veryfast',
             '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(self.temporary)],
            stdin=subprocess.PIPE,
        )

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        if self.encoder.poll() is None:
            self.encoder.kill()
            self.encoder.wait()
        self.encoder.stdin.close()
        self.temporary.unlink(missing_ok=True)

    def capture(self, rgb, env, metrics):
        state = env.sim.get_agent_state()
        image = np.array(rgb, copy=True)
        rotation = state.rotation
        self.frame = dict(
            frame=len(self.frames), position=[float(x) for x in state.position],
            rotation_wxyz=[float(rotation.w), float(rotation.x), float(rotation.y), float(rotation.z)],
            distance_to_goal_m=metrics.get('distance_to_goal'),
            rgb_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            changed_pixel_fraction=None if self.image is None else
            float(np.any(image != self.image, axis=2).mean()),
        )
        self.image = image

    def advance(self, action, rgb, env, metrics):
        frame, image = self.frame, self.image
        self.frames.append(frame)
        self.capture(rgb, env, metrics)
        frame.update(
            predicted=action['action_name'], executed=self.ACTION_NAMES[action['executed']],
            collided=bool(env.sim.previous_step_collided),
            moved_m=float(np.linalg.norm(np.subtract(self.frame['position'], frame['position']))),
        )
        collision = ' | collision' if frame['collided'] else ''
        label = f"Model {frame['predicted']}  |  Executed {frame['executed']}{collision}"
        self.write(image, frame, label)

    def write(self, rgb, frame, label, copies=1):
        panel = Image.new('RGB', self.SIZE, '#172028')
        if rgb is not None:
            panel.paste(Image.fromarray(rgb), (0, 0))
        draw = ImageDraw.Draw(panel)
        distance = frame.get('distance_to_goal_m')
        distance_text = '—' if distance is None else f'{distance:.2f} m'
        first_line = (f"{self.dataset.upper()} {self.episode_id}  |  {self.scene}  |  "
                      f"Frame {frame['frame']:03d}  |  Goal distance {distance_text}")
        instruction = self.instruction
        if len(instruction) > 105:
            instruction = instruction[:102] + '...'
        for index, line in enumerate((first_line, label, instruction)):
            draw.text((10, 486 + index * 22), line, fill='white')
        payload = panel.tobytes()
        for _ in range(copies):
            self.encoder.stdin.write(payload)

    def finish(self, episode_record):
        metrics = episode_record['metrics']
        if episode_record['failed']:
            reason = episode_record.get('failure_reason', 'Episode failed')
        elif episode_record['forced_stop']:
            reason = 'Action budget exhausted'
        elif metrics.get('success') == 1:
            reason = 'STOP within goal radius'
        else:
            reason = 'STOP outside goal radius'
        terminal = self.frame if self.image is not None else {'frame': 0}
        terminal.update(terminal=True, reason=reason)
        self.frames.append(terminal)
        self.write(self.image, terminal, reason[:108], copies=self.FPS * 2)
        self.encoder.stdin.close()
        if self.encoder.wait(timeout=60) != 0:
            raise RuntimeError(f'Video encoding failed for episode {self.episode_id}')
        self.temporary.replace(self.output)
        metadata = self.output.with_suffix('.frames.json')
        temporary_metadata = metadata.with_suffix('.tmp')
        temporary_metadata.write_text(json.dumps(
            dict(episode_id=self.episode_id, dataset=self.dataset, scene=self.scene,
                 instruction=self.instruction, fps=self.FPS, terminal_hold_frames=self.FPS * 2,
                 metrics=metrics, frames=self.frames), indent=2, allow_nan=False) + '\n')
        temporary_metadata.replace(metadata)
        return dict(file=f'videos/{self.output.name}', frames_file=f'videos/{metadata.name}',
                    observations=len(self.frames), fps=self.FPS)
