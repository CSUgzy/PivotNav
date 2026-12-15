"""Action geometry shared by the Habitat replay and SFT indexing environments."""

from qwen_vl.contracts import ACTIONS, HABITAT_IDS

REPLAY_DATASETS = {
    "r2r": ("train", "vln_r2r.yaml", "trajectory_data/R2R-CE-640x480-hfov79/train", 1.5, 0.1),
    "rxr": ("train_guide", "vln_rxr_rxrce_agent.yaml",
            "trajectory_data/RxR-CE-640x480-15deg-hfov79/train", 0.88, 0.18),
}
HABITAT_TO_CLASS = dict(zip(HABITAT_IDS, range(len(ACTIONS))))


def validate_expert_actions(actions):
    if any(type(action) is not int or action not in HABITAT_TO_CLASS for action in actions):
        raise ValueError("invalid Habitat action")
    if not actions or actions[-1] != 0 or 0 in actions[:-1]:
        raise ValueError("expected exactly one terminal STOP")


def rxr_15_degree_actions(official_actions):
    """Expand the official RxR train guide 30-degree turns to 15-degree turns."""
    validate_expert_actions(official_actions)
    return tuple(action for action in official_actions for _ in range(2 if action in (2, 3) else 1))


def replay_actions(dataset, actions):
    if dataset == "rxr":
        return rxr_15_degree_actions(actions)
    validate_expert_actions(actions)
    return tuple(actions)


def replay_geometry(dataset):
    _, _, _, height, radius = REPLAY_DATASETS[dataset]
    return dict(version=2, dataset=dataset, agent_height=height, agent_radius=radius,
                width=640, height=480, hfov=79, camera_height=1.25,
                forward_step_m=0.25, turn_angle_degrees=15, renderer="mesa")
