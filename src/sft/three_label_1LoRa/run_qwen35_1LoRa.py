"""Run the Qwen3.5-0.8B three-label experiment on the frozen Qwen3-4B folds."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from prepare_1LoRa import LABELS, dataset, label, make_plan, run_directory

MODEL = "Qwen/Qwen3.5-0.8B"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def frozen_plan(seed):
    base = run_directory("4b", seed) / "plan.json"
    raw = base.read_bytes()
    plan = json.loads(raw)
    rows = dataset()
    if plan != make_plan(rows, seed):
        raise ValueError("The data or fold assignment differs from the 4B experiment")
    run = run_directory("0.8b", seed)
    run.mkdir(parents=True, exist_ok=True)
    dest = run / "plan.json"
    if dest.exists() and dest.read_bytes() != raw:
        raise ValueError("Output directory already contains a different plan")
    dest.write_bytes(raw)
    return run, rows, plan, hashlib.sha256(raw).hexdigest()


def encode(rows, tokenizer):
    import torch
    examples = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(row["prompt"], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        ids = tokenizer.encode(prompt + label(row) + tokenizer.eos_token, add_special_tokens=False)
        if ids[:len(prefix)] != prefix or ids[-1] != tokenizer.eos_token_id:
            raise ValueError("Answer boundary or end-of-turn token mismatch")
        if tokenizer.decode(ids[len(prefix):-1]) != label(row) or len(ids) > 1024:
            raise ValueError("Invalid supervised answer or context length")
        examples.append((torch.tensor(ids), len(ids)-len(prefix)))
    return examples


def batch(examples, pad):
    import torch
    from qwen35_cv import collate
    ids, mask = collate([tokens for tokens,_ in examples], pad)
    lengths = torch.tensor([n for _,n in examples], device=ids.device)
    width = max(n for _,n in examples)
    targets = ids[:, -width:].clone()
    targets.masked_fill_(torch.arange(width, device=ids.device) < width-lengths[:,None], -100)
    return ids, mask, targets, sum(n for _,n in examples)


def loss_sum(model, packed):
    import torch.nn.functional as F
    ids, mask, targets, _ = packed
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False,
                   logits_to_keep=targets.shape[1]+1).logits
    return F.cross_entropy(logits[:,:-1].float().reshape(-1,logits.shape[-1]),
                           targets.reshape(-1), ignore_index=-100, reduction="sum")


def train_fold(model, tok, train, held, smoke, seed, out):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_linear_schedule_with_warmup
    from qwen35_cv import REVISIONS
    from common import write_json

    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=.05, bias="none",
        target_modules=r".*language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"))
    model.peft_config["default"].base_model_name_or_path = MODEL
    model.peft_config["default"].revision = REVISIONS["0.8B"]
    splits = [encode(part,tok) for part in (train,held)]
    diagnostics = []
    model.eval()
    with torch.no_grad():
        for part in splits:
            ordered = sorted(part,key=lambda ex:len(ex[0]))
            batches = []
            for i in range(0,len(ordered),16):
                examples = ordered[i:i+16]
                packed = batch(examples,tok.pad_token_id)
                ids, mask, targets, count = packed
                for j,(tokens,n) in enumerate(examples):
                    assert torch.equal(targets[j][targets[j]!=-100].cpu(),tokens[-n:])
                if i==0:
                    labels = torch.full_like(ids,-100)
                    labels[:,-targets.shape[1]:] = targets
                    ref = model(input_ids=ids,attention_mask=mask,labels=labels,use_cache=False).loss
                    torch.testing.assert_close(loss_sum(model,packed)/count, ref.float(),
                                               atol=5e-4,rtol=2e-3)
                batches.append(packed)
            diagnostics.append(batches)
    def measure(step):
        model.eval()
        record = {"step":step}
        with torch.no_grad():
            for name,batches in zip(("training","validation"),diagnostics):
                count = sum(b[3] for b in batches)
                record[name] = sum(loss_sum(model,b).item() for b in batches)/count
                record[name+"_tokens"] = count
        with (out/"fold-loss.jsonl").open("a") as stream:
            print(json.dumps(record,allow_nan=False),file=stream)
        model.train()
    steps = 5 if smoke else 2*math.ceil(len(train)/8)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=5e-5,weight_decay=0.)
    scheduler = get_linear_schedule_with_warmup(opt, math.ceil(.05*steps), steps)
    history = []
    model.train()
    if not smoke:
        measure(0)
    for epoch in range(2):
        order = torch.randperm(len(train),generator=torch.Generator().manual_seed(seed+epoch)).tolist()
        for i in range(0,len(order),8):
            group = [splits[0][j] for j in order[i:i+8]]
            tokens = sum(n for _,n in group)
            loss = 0.
            for j in range(0,len(group),4):
                part = loss_sum(model,batch(group[j:j+4],tok.pad_token_id))/tokens
                part.backward()
                loss += part.item()
            norm = torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
            step = len(history)+1
            history.append(dict(step=step,loss=loss,grad_norm=norm.item(),learning_rate=opt.param_groups[0]["lr"]))
            opt.step()
            scheduler.step()
            opt.zero_grad(set_to_none=True)
            if not smoke and (step%32==0 or step==steps):
                measure(step)
            if step==steps:
                break
        if len(history)==steps:
            break
    if len(history)!=steps or not any(p.detach().count_nonzero().item() for k,p in model.named_parameters() if "lora_B." in k):
        raise RuntimeError("Training did not finish or adapter did not update")
    write_json(out/"trainer_state.json",dict(log_history=history))
    model.save_pretrained(out/"adapter",save_embedding_layers=False)
    longest = max(len(ids) for part in splits for ids,_ in part)
    return model, dict(steps=steps,max_tokens=longest,max_length=512 if longest<=512 else 1024,
                       mask_verified=len(train)+len(held),microbatch=4,gradient_accumulation_steps=2,
                       label_token_ids={k:tok.encode(k,add_special_tokens=False) for k in LABELS})


def stage(run,rows,plan,plan_hash,name,seed,fold=1):
    from common import write_json
    from evaluate import predict
    from qwen35_cv import REVISIONS, load
    from transformers import set_seed
    out = run / (f"fold-{fold}" if name=="fold" else name)
    info = dict(model=MODEL,revision=REVISIONS["0.8B"],seed=seed,stage=name,
                dataset_sha256=plan["sha256"],plan_sha256=plan_hash)
    if out.exists():
        done = json.loads((out/"done.json").read_bytes())
        if any(done[k]!=v for k,v in info.items()):
            raise ValueError(f"Different experiment in {out}")
        return
    set_seed(seed)
    model,tok = load("0.8B")
    with TemporaryDirectory(dir=run) as tmp:
        work = Path(tmp)/"stage"
        work.mkdir()
        evaluation = rows
        if name!="raw":
            train = [r for r in rows if plan["assignment"][r["query_id"]]!=fold]
            held = [r for r in rows if plan["assignment"][r["query_id"]]==fold]
            model,training = train_fold(model,tok,train,held,name=="smoke",seed,work)
            info.update(training)
            evaluation = held if name=="fold" else [next(r for r in held if label(r)==c) for c in LABELS]
        model.eval()
        predictions = predict(model,tok,evaluation)
        with (work/"predictions.jsonl").open("w",encoding="utf8") as stream:
            for pred,row in zip(predictions,evaluation,strict=True):
                answer = pred["raw"].strip()
                pred.update(prediction=answer if answer in LABELS else "Invalid",source=row["source"],
                            fold=plan["assignment"][row["query_id"]])
                print(json.dumps(pred,ensure_ascii=False),file=stream)
        write_json(work/"done.json",dict(**info,n=len(evaluation)))
        work.rename(out)
    print("Completed",out.name,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--prepare-only",action="store_true")
    args = parser.parse_args()
    run,rows,plan,digest = frozen_plan(args.seed)
    print(len(rows),"examples, fold sizes:",[f["rows"] for f in plan["folds"]],flush=True)
    if not args.prepare_only:
        import torch
        from importlib.metadata import version
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("A BF16 CUDA GPU is required")
        env = dict(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                   versions={k:version(k) for k in ("torch","transformers","peft","accelerate")})
        (run/"environment.json").write_text(json.dumps(env,indent=2)+"\n", encoding="utf8")
        for name in ("smoke","raw"):
            stage(run,rows,plan,digest,name,args.seed)
        for fold in range(1,6):
            stage(run,rows,plan,digest,"fold",args.seed,fold)
