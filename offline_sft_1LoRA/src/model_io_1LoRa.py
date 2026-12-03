"""Model loading, answer masking and greedy decoding for offline single-LoRA SFT."""
import inspect
import json
import os

import torch
from transformers import GenerationConfig
from transformers.generation import GenerationMixin

from prepare_1LoRa import LABELS, ROOT

# Repository ID, pinned revision, per-device batch size and accumulation steps.
MODELS = {
    "4b": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554", 4, 2),
    "8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", 2, 4),
}
REVISIONS = {"0.8B": "2fc06364715b967f1860aea9cf38778875588b17"}


def load_model(size):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a BF16-capable CUDA GPU")
    model_id, revision, _, _ = MODELS[size]
    location, options = model_id, {"revision": revision}
    if "SFT_MODELS_DIR" in os.environ:
        location = ROOT.parent / os.environ["SFT_MODELS_DIR"] / model_id.split("/")[1]
        if (location / "REVISION").read_text().strip() != revision:
            raise ValueError(f"Unexpected model revision for {model_id}")
        options = {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(location, **options)
    model = AutoModelForCausalLM.from_pretrained(location, **options, dtype=torch.bfloat16,
                                                attn_implementation="sdpa", device_map={"": 0})
    return model, tokenizer


def permission_prompt(tokenizer, messages, **options):
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         enable_thinking=False, **options)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def load_qwen35(size):
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    folder = ROOT.parent / os.environ.get("SFT_MODELS_DIR", "models") / f"Qwen3.5-{size}"
    if (folder / "REVISION").read_text().strip() != REVISIONS[size]:
        raise ValueError("Unexpected model revision")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model, info = AutoModelForImageTextToText.from_pretrained(
        folder, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0},
        attn_implementation="sdpa", output_loading_info=True)
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError(f"Incomplete checkpoint: {info}")
    return model, tokenizer


def collate(examples, pad_id):
    ids = torch.nn.utils.rnn.pad_sequence(examples, batch_first=True,
                                          padding_value=pad_id, padding_side="left").cuda()
    lengths = torch.tensor([len(x) for x in examples], device=ids.device)
    mask = torch.arange(ids.shape[1], device=ids.device) >= ids.shape[1] - lengths[:, None]
    return ids, mask.long()


def encode(rows, tokenizer, max_length):
    """Use Qwen's assistant prefix and supervise the answer plus the end-of-turn token."""
    from datasets import Dataset

    encoded = []
    for row in rows:
        prompt_ids = permission_prompt(tokenizer, row["prompt"])
        complete = tokenizer.apply_chat_template(row["prompt"] + row["completion"], tokenize=True)
        if complete[:len(prompt_ids)] != prompt_ids:
            raise ValueError(f"Chat template prefix mismatch for query {row['query_id']}.")
        suffix = complete[len(prompt_ids):]
        end = suffix.index(tokenizer.eos_token_id)
        if tokenizer.decode(suffix[:end]) != row["completion"][0]["content"]:
            raise ValueError("Tokenized answer differs from the source label.")
        if tokenizer.decode(suffix[end+1:]).strip():
            raise ValueError("Unexpected content after the assistant end-of-turn token.")
        answer = suffix[:end+1]
        ids = prompt_ids + answer
        if len(ids) > max_length:
            raise ValueError(f"Example exceeds {max_length} tokens; refusing to truncate its answer.")
        encoded.append({"input_ids": ids, "completion_mask": [0]*len(prompt_ids) + [1]*len(answer)})
    return Dataset.from_list(encoded)


def verify_supervision(dataset, collate, rows, tokenizer, batch_size):
    """Check the actual labels fed to the trainer, including padded positions."""
    for start in range(0, len(dataset), batch_size):
        examples = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        batch = collate(examples)
        for i, example in enumerate(examples):
            labels = batch["labels"][i]
            input_ids = batch["input_ids"][i]
            supervised = labels != -100
            expected = example["completion_mask"] + [0] * (len(labels) - len(example["completion_mask"]))
            if supervised.tolist() != list(map(bool, expected)):
                raise RuntimeError("Prompt or padding was included in the loss.")
            tokens = labels[supervised].tolist()
            if (not torch.equal(labels[supervised], input_ids[supervised])
                    or tokens[-1] != tokenizer.eos_token_id
                    or tokenizer.decode(tokens[:-1]) != rows[start+i]["completion"][0]["content"]):
                raise RuntimeError("Supervised tokens do not match the gold answer and end-of-turn token.")


@torch.inference_mode()
def predict(model, tokenizer, rows):
    """Decode with the same greedy settings during validation and standalone evaluation."""
    generation = GenerationConfig(do_sample=False, max_new_tokens=8, use_cache=True,
                                  eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    # Transformers 4 exposes this switch. Transformers 5 removed the argument.
    options = {"use_model_defaults": False} if "use_model_defaults" in inspect.signature(
        GenerationMixin.generate).parameters else {}
    results = []
    previous_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        for start in range(0, len(rows), 8):
            batch = rows[start:start+8]
            inputs = permission_prompt(tokenizer, [row["prompt"] for row in batch],
                                       padding=True, return_tensors="pt", return_dict=True).to(model.device)
            output = model.generate(**inputs, generation_config=generation,
                                    **options, do_sample=False)
            texts = tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            for row, raw in zip(batch, texts, strict=True):
                answer = raw.strip()
                results.append({"query_id": row["query_id"], "input": row["prompt"][-1]["content"],
                                "gold": row["completion"][0]["content"], "raw": raw,
                                "prediction": answer if answer in LABELS else "Invalid"})
    finally:
        tokenizer.padding_side = previous_padding
    return results
