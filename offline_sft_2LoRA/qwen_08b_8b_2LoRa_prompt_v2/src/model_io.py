"""Load the pinned local checkpoint and feed the same chat template to both adapters."""
import os
from pathlib import Path

from prepare import ROOT, SETTINGS, STAGE_LABELS, stage_prompt


def load_model():
    import torch
    from transformers import AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training and generation require a BF16-capable CUDA GPU")
    model = SETTINGS["model"]
    folder = (ROOT / Path(os.environ.get("QWEN_MODEL_DIR", model["directory"]))).resolve()
    if (folder / "REVISION").read_text(encoding="utf8").strip() != model["revision"]:
        raise ValueError(f"Unexpected checkpoint revision in {folder}")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    options = dict(local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
    if model["backend"] == "qwen35":
        from transformers import AutoModelForImageTextToText
        base, info = AutoModelForImageTextToText.from_pretrained(folder, output_loading_info=True, **options)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError("The local Qwen3.5 model has missing or mismatched weights")
    else:
        from transformers import AutoModelForCausalLM
        base = AutoModelForCausalLM.from_pretrained(folder, **options)
    return base, tokenizer


def generation_prefix(tokenizer, messages, **options):
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         enable_thinking=False, **options)


def encode_dataset(rows, tokenizer, label_ids):
    """Mask the prompt and supervise the answer as it occurs in the assistant turn plus EOS."""
    from datasets import Dataset

    encoded = []
    for row in rows:
        gold = row["completion"][0]["content"]
        prefix = generation_prefix(tokenizer, row["prompt"])
        complete = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=True)
        if complete[:len(prefix)] != prefix:
            raise ValueError(f"Chat template prefix mismatch on line {row['dataset_line']}")
        suffix = complete[len(prefix):]
        end = suffix.index(tokenizer.eos_token_id)
        if suffix[:end] != label_ids[gold] or tokenizer.decode(suffix[:end]) != gold:
            raise ValueError(f"Unexpected in-context label tokens on line {row['dataset_line']}")
        if tokenizer.decode(suffix[end+1:]).strip():
            raise ValueError("Unexpected text after the assistant end-of-turn token")
        answer = suffix[:end+1]
        ids = prefix + answer
        if len(ids) > SETTINGS["sft"]["max_length"]:
            raise ValueError(f"Example on line {row['dataset_line']} exceeds max_length")
        encoded.append({"input_ids": ids, "completion_mask": [0]*len(prefix) + [1]*len(answer)})
    return Dataset.from_list(encoded)


def verify_supervision(dataset, collate, rows, tokenizer, batch_size):
    import torch

    for start in range(0, len(dataset), batch_size):
        examples = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        packed = collate(examples)
        for i, example in enumerate(examples):
            labels = packed["labels"][i]
            supervised = labels != -100
            mask = example["completion_mask"]
            expected = mask + [0] * (len(labels) - len(mask))
            if supervised.tolist() != list(map(bool, expected)):
                raise RuntimeError("Prompt or padding included in loss")
            tokens = labels[supervised].tolist()
            if (not torch.equal(labels[supervised], packed["input_ids"][i][supervised])
                    or tokens[-1] != tokenizer.eos_token_id
                    or tokenizer.decode(tokens[:-1]) != rows[start+i]["completion"][0]["content"]):
                raise RuntimeError("Masked tokens differ from the intended assistant answer")


def decode(model, tokenizer, stage, rows):
    import torch
    from transformers import GenerationConfig

    decoding = SETTINGS["decoding"]
    config = GenerationConfig(do_sample=decoding["do_sample"], max_new_tokens=decoding["max_new_tokens"],
                              use_cache=True, eos_token_id=tokenizer.eos_token_id,
                              pad_token_id=tokenizer.pad_token_id)
    size = decoding["batch_size"]
    previous_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()
    predictions = []
    try:
        with torch.inference_mode():
            for start in range(0, len(rows), size):
                batch = rows[start:start+size]
                # Some routed examples have original gold No. Inference uses only the user message.
                prompts = [stage_prompt(stage, r["prompt"][1]) for r in batch]
                inputs = generation_prefix(tokenizer, prompts, padding=True,
                                           return_tensors="pt", return_dict=True).to(model.device)
                options = {"use_model_defaults": False} if SETTINGS["model"]["backend"] == "trl" else {}
                generated = model.generate(**inputs, generation_config=config, do_sample=False, **options)
                tail = generated[:, inputs.input_ids.shape[1]:]
                raw_texts = tokenizer.batch_decode(tail, skip_special_tokens=True)
                for row, raw in zip(batch, raw_texts, strict=True):
                    identity = {k: row[k] for k in ("dataset_line", "query_id", "source", "fold", "gold")}
                    answer = raw.strip()
                    predictions.append(dict(**identity, raw=raw,
                                           prediction=answer if answer in STAGE_LABELS[stage] else "Invalid"))
    finally:
        tokenizer.padding_side = previous_padding
    return predictions
