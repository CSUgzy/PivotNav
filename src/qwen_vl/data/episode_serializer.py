"""Append-only chat fragments for streaming one navigation episode.

An episode is the instruction prefix followed, per step, by one observation
block (the current 640x480 RGB view as 300 visual tokens) and the model's
canonical text action, closed by ``<|im_end|>`` and a newline.
"""

import hashlib
import torch
from PIL import Image
from qwen_vl.contracts import ACTIONS, HABITAT_IDS, OUTPUT_MODE, serializer_version
from qwen_vl.data.chat_template import QWEN3_5_NON_THINKING_CHAT_TEMPLATE
from qwen_vl.memory.contract import parse_memory_spec

IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
SYSTEM = (
    "You control a navigation agent. Follow the instruction using the current RGB view.\n"
    "Reply with exactly one action: MOVE_FORWARD, TURN_LEFT, TURN_RIGHT, or STOP.\n"
    "Instruction: "
)
MAX_RESPONSE_TOKENS = 16


class EpisodeSerializer:
    def __init__(self, processor, config):
        self.processor, self.config = processor, config
        self.tokenizer = processor.tokenizer
        self.mode = config["model"]["output_mode"]
        if self.mode != OUTPUT_MODE:
            raise ValueError(f"Unsupported output mode {self.mode!r}")
        self.tokenizer.chat_template = QWEN3_5_NON_THINKING_CHAT_TEMPLATE
        for token, expected in [
            ("<|im_end|>", 248046),
            ("<|im_start|>", 248045),
            ("<|vision_start|>", 248053),
            ("<|vision_end|>", 248054),
        ]:
            if self.tokenizer.convert_tokens_to_ids(token) != expected:
                raise ValueError(f"Unexpected tokenizer: {token}")
        self.eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.image_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.separator = self.ids("\n")
        self.action_ids = [self.ids(a) + [self.eos] for a in ACTIONS]
        if max(map(len, self.action_ids)) > MAX_RESPONSE_TOKENS:
            raise ValueError("Canonical action exceeds response budget")
        # Preserve the existing template bytes, including its Jinja escapes.
        self.observation_text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": IMAGE}],
            tokenize=False,
            add_generation_prompt=True,
        )
        self.template_hash = hashlib.sha256(
            QWEN3_5_NON_THINKING_CHAT_TEMPLATE.encode()
        ).hexdigest()

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def text_block(self, ids):
        ids = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": ids, "mm_token_type_ids": torch.zeros_like(ids)}

    def encode_prefix(self, instruction):
        rendered = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM + instruction},
                {"role": "user", "content": IMAGE},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        if not rendered.endswith(self.observation_text):
            raise ValueError("Chat renderer rewrites historical fragments")
        text = rendered[: -len(self.observation_text)]
        result = self.text_block(self.ids(text))
        if (
            result["input_ids"].numel()
            > self.config["observations"]["max_prefix_tokens"]
        ):
            raise ValueError("Instruction prefix exceeds admission cap")
        return result

    def encode_observation(self, rgb, step_id=0):
        image = rgb if isinstance(rgb, Image.Image) else Image.fromarray(rgb)
        if image.mode != "RGB" or image.size != (640, 480):
            raise ValueError(f"Expected RGB 640x480, got {image.mode} {image.size}")
        block = dict(
            self.processor(
                text=[self.observation_text],
                images=[image],
                return_tensors="pt",
                add_special_tokens=False,
            )
        )
        if block["image_grid_thw"].tolist() != [[1, 30, 40]]:
            raise ValueError(f"Unexpected image grid {block['image_grid_thw']}")
        ids = block["input_ids"]
        if int(ids.eq(self.image_id).sum()) != 300:
            raise ValueError("Expected 300 actual expanded image tokens")
        block["mm_token_type_ids"] = ids.eq(self.image_id).long()
        block.pop("attention_mask", None)
        cap = self.config["observations"]["max_step_group_tokens"]
        reserve = MAX_RESPONSE_TOKENS + len(self.separator)
        if ids.numel() + reserve > cap:
            raise ValueError(
                f"Step {step_id} exceeds cap including response reservation"
            )
        return block

    def metadata(self):
        """Checkpoint contract; ``load_checkpoint`` requires it to equal ``navigation.json``."""
        return dict(
            serializer=serializer_version(self.config),
            template_sha256=self.template_hash,
            actions=list(ACTIONS),
            habitat_ids=list(HABITAT_IDS),
            action_token_ids=self.action_ids,
            eos=self.eos,
            separator_ids=self.separator,
            rgb_shape=[480, 640, 3],
            position_convention="logical_text_plus_native_mrope_v1",
            rotary_precision="fp32_preserved_across_module_casts_v1",
            config=self.config,
            episodic=parse_memory_spec(self.config).to_dict(),
        )
