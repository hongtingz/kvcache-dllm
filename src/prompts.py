"""
Paper-faithful GSM8K prompt builders and stop-sequence post-processing.

Each prompt style mirrors the corresponding paper's official evaluation setup:
- ``zero_shot``: Zero-shot user chat turn (Phase 0 smoke baseline).
- ``llada_4shot_opencompass``: 4-shot multi-turn OpenCompass GSM8K chat prompt
  (Nie et al., 2025, Table 8; third_party/LLaDA/opencompass/.../gsm8k_gen_1d7fe4.py).
- ``dkv_zero_shot``: 0-shot step-by-step prompt from simple-evals / dKV-Cache
  (Ma et al., 2025, Table 1 & Sec. 4.1; third_party/dKV-Cache/llada_generate.py).
- ``lm_eval_5shot``: 5-shot lm-eval GSM8K prompt wrapped in a single user chat turn
  (Wu et al., 2025, Table 1; third_party/Fast-dLLM/v1/llada/eval_llada.py & eval_gsm8k.sh).
- ``lm_eval_8shot``: 8-shot lm-eval GSM8K prompt wrapped in a single user chat turn
  (Wu et al., 2025, Table 5).
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

# Exact 4-shot GSM8K examples from third_party/LLaDA/opencompass/.../gsm8k_gen_1d7fe4.py
OPENCOMPASS_GSM8K_4SHOT_TURNS: List[Tuple[str, str]] = [
    (
        "Question: Angelo and Melanie want to plan how many hours over the next week "
        "they should study together for their test next week. They have 2 chapters of "
        "their textbook to study and 4 worksheets to memorize. They figure out that "
        "they should dedicate 3 hours to each chapter of their textbook and 1.5 hours "
        "for each worksheet. If they plan to study no more than 4 hours each day, how "
        "many days should they plan to study total over the next week if they take a "
        "10-minute break every hour, include 3 10-minute snack breaks each day, and "
        "30 minutes for lunch each day?\nLet's think step by step\nAnswer:",
        "Angelo and Melanie think they should dedicate 3 hours to each of the 2 "
        "chapters, 3 hours x 2 chapters = 6 hours total.\n"
        "For the worksheets they plan to dedicate 1.5 hours for each worksheet, "
        "1.5 hours x 4 worksheets = 6 hours total.\n"
        "Angelo and Melanie need to start with planning 12 hours to study, at 4 hours "
        "a day, 12 / 4 = 3 days.\n"
        "However, they need to include time for breaks and lunch. Every hour they "
        "want to include a 10-minute break, so 12 total hours x 10 minutes = 120 "
        "extra minutes for breaks.\n"
        "They also want to include 3 10-minute snack breaks, 3 x 10 minutes = 30 "
        "minutes.\n"
        "And they want to include 30 minutes for lunch each day, so 120 minutes for "
        "breaks + 30 minutes for snack breaks + 30 minutes for lunch = 180 minutes, "
        "or 180 / 60 minutes per hour = 3 extra hours.\n"
        "So Angelo and Melanie want to plan 12 hours to study + 3 hours of breaks = "
        "15 hours total.\n"
        "They want to study no more than 4 hours each day, 15 hours / 4 hours each "
        "day = 3.75\n"
        "They will need to plan to study 4 days to allow for all the time they need.\n"
        "The answer is 4\n",
    ),
    (
        "Question: Mark's basketball team scores 25 2 pointers, 8 3 pointers and 10 "
        "free throws.  Their opponents score double the 2 pointers but half the 3 "
        "pointers and free throws.  What's the total number of points scored by both "
        "teams added together?\nLet's think step by step\nAnswer:",
        "Mark's team scores 25 2 pointers, meaning they scored 25*2= 50 points in 2 "
        "pointers.\n"
        "His team also scores 6 3 pointers, meaning they scored 8*3= 24 points in 3 "
        "pointers\n"
        "They scored 10 free throws, and free throws count as one point so they "
        "scored 10*1=10 points in free throws.\n"
        "All together his team scored 50+24+10= 84 points\n"
        "Mark's opponents scored double his team's number of 2 pointers, meaning "
        "they scored 50*2=100 points in 2 pointers.\n"
        "His opponents scored half his team's number of 3 pointers, meaning they "
        "scored 24/2= 12 points in 3 pointers.\n"
        "They also scored half Mark's team's points in free throws, meaning they "
        "scored 10/2=5 points in free throws.\n"
        "All together Mark's opponents scored 100+12+5=117 points\n"
        "The total score for the game is both team's scores added together, so it is "
        "84+117=201 points\n"
        "The answer is 201\n",
    ),
    (
        "Question: Bella has two times as many marbles as frisbees. She also has 20 "
        "more frisbees than deck cards. If she buys 2/5 times more of each item, what "
        "would be the total number of the items she will have if she currently has 60 "
        "marbles?\nLet's think step by step\nAnswer:",
        "When Bella buys 2/5 times more marbles, she'll have increased the number of "
        "marbles by 2/5*60 = 24\n"
        "The total number of marbles she'll have is 60+24 = 84\n"
        "If Bella currently has 60 marbles, and she has two times as many marbles as "
        "frisbees, she has 60/2 = 30 frisbees.\n"
        "If Bella buys 2/5 times more frisbees, she'll have 2/5*30 = 12 more "
        "frisbees.\n"
        "The total number of frisbees she'll have will increase to 30+12 = 42\n"
        "Bella also has 20 more frisbees than deck cards, meaning she has 30-20 = 10 "
        "deck cards\n"
        "If she buys 2/5 times more deck cards, she'll have 2/5*10 = 4 more deck "
        "cards.\n"
        "The total number of deck cards she'll have is 10+4 = 14\n"
        "Together, Bella will have a total of 14+42+84 = 140 items\n"
        "The answer is 140\n",
    ),
    (
        "Question: A group of 4 fruit baskets contains 9 apples, 15 oranges, and 14 "
        "bananas in the first three baskets and 2 less of each fruit in the fourth "
        "basket. How many fruits are there?\nLet's think step by step\nAnswer:",
        "For the first three baskets, the number of apples and oranges in one basket "
        "is 9+15=24\n"
        "In total, together with bananas, the number of fruits in one basket is "
        "24+14=38 for the first three baskets.\n"
        "Since there are three baskets each having 38 fruits, there are 3*38=114 "
        "fruits in the first three baskets.\n"
        "The number of apples in the fourth basket is 9-2=7\n"
        "There are also 15-2=13 oranges in the fourth basket\n"
        "The combined number of oranges and apples in the fourth basket is 13+7=20\n"
        "The fourth basket also contains 14-2=12 bananas.\n"
        "In total, the fourth basket has 20+12=32 fruits.\n"
        "The four baskets together have 32+114=146 fruits.\n"
        "The answer is 146\n",
    ),
]

DKV_ZERO_SHOT_PREFIX = (
    "Please answer the question step by step and put the answer in \\boxed{}."
)

LM_EVAL_FEWSHOT_SEED = 1234

STOP_SEQUENCES_BY_STYLE: Dict[str, Tuple[str, ...]] = {
    "zero_shot": (),
    "llada_4shot_opencompass": ("Question:", "<|eot_id|>", "<|endoftext|>"),
    "dkv_zero_shot": ("<|eot_id|>", "<|endoftext|>"),
    "lm_eval_5shot": ("Question:", "</s>", "<|im_end|>", "<|eot_id|>", "<|endoftext|>"),
    "lm_eval_8shot": ("Question:", "</s>", "<|im_end|>", "<|eot_id|>", "<|endoftext|>"),
}

VALID_PROMPT_STYLES = tuple(STOP_SEQUENCES_BY_STYLE.keys())


def sample_lm_eval_fewshot_indices(
    n_train: int,
    num_fewshot: int,
    seed: int = LM_EVAL_FEWSHOT_SEED,
) -> List[int]:
    """Deterministically sample few-shot indices from GSM8K train split (lm-eval default seed 1234)."""
    rng = random.Random(seed)
    return rng.sample(range(n_train), num_fewshot)


def select_warmup_train_indices(
    n_train: int,
    n_warmup: int,
    exclude_indices: Sequence[int] = (),
) -> List[int]:
    """Pick ``n_warmup`` GSM8K train indices disjoint from ``exclude_indices``."""
    excluded = set(exclude_indices)
    chosen: List[int] = []
    for idx in range(n_train):
        if idx not in excluded:
            chosen.append(idx)
            if len(chosen) == n_warmup:
                break
    if len(chosen) < n_warmup:
        raise ValueError(
            f"Unable to select {n_warmup} warm-up problems from n_train={n_train}"
        )
    return chosen


def build_lm_eval_fewshot_prefix(
    fewshot_examples: Sequence[Dict[str, str]],
) -> str:
    """Format lm-eval GSM8K few-shot context: ``Question: ...\nAnswer: ...\n\n``."""
    parts = []
    for ex in fewshot_examples:
        parts.append(f"Question: {ex['question']}\nAnswer: {ex['answer']}")
    return "\n\n".join(parts) + "\n\n" if parts else ""


def build_gsm8k_messages(
    question: str,
    prompt_style: str,
    fewshot_examples: Optional[Sequence[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """Build chat messages for a GSM8K question under the given paper prompt style."""
    if prompt_style not in STOP_SEQUENCES_BY_STYLE:
        raise ValueError(
            f"Unknown prompt_style={prompt_style!r}; expected one of {VALID_PROMPT_STYLES}"
        )

    if prompt_style == "zero_shot":
        return [{"role": "user", "content": question}]

    if prompt_style == "llada_4shot_opencompass":
        messages: List[Dict[str, str]] = []
        for user_q, bot_a in OPENCOMPASS_GSM8K_4SHOT_TURNS:
            messages.append({"role": "user", "content": user_q})
            messages.append({"role": "assistant", "content": bot_a})
        messages.append(
            {
                "role": "user",
                "content": f"Question: {question}\nLet's think step by step\nAnswer:",
            }
        )
        return messages

    if prompt_style == "dkv_zero_shot":
        return [{"role": "user", "content": DKV_ZERO_SHOT_PREFIX + question}]

    if prompt_style in ("lm_eval_5shot", "lm_eval_8shot"):
        expected_k = 5 if prompt_style == "lm_eval_5shot" else 8
        if fewshot_examples is None or len(fewshot_examples) != expected_k:
            raise ValueError(
                f"prompt_style={prompt_style!r} requires {expected_k} fewshot_examples, "
                f"got {0 if fewshot_examples is None else len(fewshot_examples)}"
            )
        prefix = build_lm_eval_fewshot_prefix(fewshot_examples)
        content = f"{prefix}Question: {question}\nAnswer:"
        return [{"role": "user", "content": content}]

    raise AssertionError(f"Unhandled prompt_style={prompt_style!r}")


def format_gsm8k_chat_prompt(
    tokenizer,
    question: str,
    prompt_style: str,
    fewshot_examples: Optional[Sequence[Dict[str, str]]] = None,
) -> str:
    """Apply tokenizer's chat template to the messages built for ``prompt_style``."""
    messages = build_gsm8k_messages(
        question=question,
        prompt_style=prompt_style,
        fewshot_examples=fewshot_examples,
    )
    return tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )


def truncate_at_stop_sequences(
    text: str,
    stop_sequences: Sequence[str],
) -> str:
    """Truncate ``text`` at the earliest occurrence of any stop sequence."""
    if not stop_sequences:
        return text
    earliest = len(text)
    for seq in stop_sequences:
        if not seq:
            continue
        idx = text.find(seq)
        if idx != -1 and idx < earliest:
            earliest = idx
    return text[:earliest]


def decode_and_postprocess(
    tokenizer,
    gen_ids,
    prompt_style: str,
    eos_pad_id: int = 126081,
) -> Tuple[str, int]:
    """
    Decode generated token IDs, apply paper stop-sequence truncation (matching
    Fast-dLLM eval_llada.py), and return ``(clean_text, effective_non_eos_tokens)``.
    """
    stop_seqs = STOP_SEQUENCES_BY_STYLE[prompt_style]
    if not stop_seqs:
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        eff_tokens = int(sum(int(t) != eos_pad_id for t in gen_ids))
        return text, eff_tokens

    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    truncated = truncate_at_stop_sequences(raw_text, stop_seqs)
    re_ids = tokenizer(truncated, add_special_tokens=False)["input_ids"]
    eff_tokens = int(sum(int(t) != eos_pad_id for t in re_ids))
    clean_text = tokenizer.decode(re_ids, skip_special_tokens=True)
    return clean_text, eff_tokens
