"""Action vocabulary and serializer contract (no model/CUDA imports).

Imported by both the Habitat process (Python 3.10) and the model process.
"""

ACTIONS = ("MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP")
HABITAT_IDS = (1, 2, 3, 0)
# Released GlanceNav checkpoints answer each observation with one canonical action as text.
OUTPUT_MODE = "qwen_text"
SERIALIZER = "vln_append_only_chat_v1"


def serializer_version(config):
    mode = config["model"]["output_mode"]
    if mode != OUTPUT_MODE:
        raise ValueError(f"Unsupported output mode {mode!r}; released checkpoints use {OUTPUT_MODE!r}")
    return SERIALIZER


def parse_action(text):
    text = text.strip()
    if text not in ACTIONS:
        raise ValueError(f"Invalid navigation response: {text!r}")
    return ACTIONS.index(text)


def invalid_policy_response(error):
    return any(reason in str(error) for reason in (
        "Invalid navigation response", "Forbidden structural token", "Response limit reached",
    ))


def action_result(class_id, **metadata):
    if class_id not in range(4):
        raise ValueError(f"Invalid class: {class_id}")
    return dict(
        class_id=class_id,
        action_name=ACTIONS[class_id],
        habitat_action_id=HABITAT_IDS[class_id],
        **metadata,
    )
