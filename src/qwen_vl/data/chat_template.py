"""Qwen3.5 non-thinking chat template used by every GlanceNav checkpoint.

Its SHA-256 is part of the checkpoint contract (``navigation.json``), so the
bytes below must not change.
"""

QWEN3_5_NON_THINKING_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\\n' }}"
    "{% if message['role'] == 'assistant' %}"
    "{{ '<think>\\n\\n</think>\\n\\n' + message['content'] }}"
    "{% else %}{{ message['content'] }}{% endif %}"
    "{{ '<|im_end|>' + '\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}"
    "{{ '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}"
    "{% endif %}"
)
