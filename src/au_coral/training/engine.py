"""Training and evaluation loops."""
import json
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from .metrics import metrics_from_confusion
from .losses import coral, shuffle_vectors
from .state import rng_state, restore_rng, atomic_save, recover_log


def batch_hash(sample_ids):
    """Fingerprint ordered IDs without storing each filename in the step log."""
    payload = json.dumps(list(sample_ids), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def forward(model, batch, device, generator=None):
    p, valid = batch["p"].to(device), batch["valid"].to(device)
    changed = eligible = 0
    if generator is not None:
        p, changed, eligible = shuffle_vectors(p, valid, generator)
    return model(batch["image"].to(device), p, valid), p, changed, eligible


@torch.no_grad()
def evaluate(model, loader, device, output=None, generator=None):
    model.eval()
    confusion = torch.zeros(7, 7, dtype=torch.long)
    arrays = {key: [] for key in ("labels", "logits", "g", "z", "p", "valid")}
    ids, attention_ids, maps = [], [], []
    changed = eligible = 0
    for batch in loader:
        result, p, c, e = forward(model, batch, device, generator)
        changed += c
        eligible += e
        labels = batch["label"]
        predictions = result["logits"].argmax(1).cpu()
        confusion += torch.bincount(labels * 7 + predictions, minlength=49).reshape(7, 7)
        if output is not None:
            ids.extend(batch["id"])
            arrays["labels"].append(labels.numpy())
            for key in ("logits", "g", "z"):
                arrays[key].append(result[key].cpu().numpy())
            arrays["p"].append(p.cpu().numpy())
            arrays["valid"].append(batch["valid"].numpy())
            remaining = 64 - len(attention_ids)
            if remaining > 0 and result["attention"] is not None:
                attention_ids.extend(batch["id"][:remaining])
                maps.append(result["attention"][:remaining].cpu().numpy())
    metrics = metrics_from_confusion(confusion)
    metrics.update(shuffle_changed=changed, shuffle_eligible=eligible)
    if output is not None:
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate evaluation IDs")
        np.savez_compressed(output / "predictions.npz", ids=np.asarray(ids),
                            **{k: np.concatenate(v) for k, v in arrays.items()})
        if maps:
            np.savez_compressed(output / "attention.npz", ids=np.asarray(attention_ids),
                                attention=np.concatenate(maps))
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def train(model, source_loader, target_loader, validation_loader, config, contract, output, resume=None):
    device = torch.device(config["device"])
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad),
                                lr=config["learning_rate"], momentum=config["momentum"],
                                weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["steps"])
    source, target = source_loader, target_loader
    generator = torch.Generator().manual_seed(45) if config["shuffle_train"] else None
    best = -1.
    best_step, best_model, start = 0, None, 0
    torch.manual_seed(42)
    if resume is not None:
        if resume.get("schema_version") != 2 or resume["contract"] != contract:
            raise ValueError("Resume checkpoint schema or run contract differs")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        source.load_state_dict(resume["source_stream"])
        target.load_state_dict(resume["target_stream"])
        start = resume["step"]
        if source.consumed != start or target.consumed != start:
            raise ValueError("Stream cursor differs from checkpoint step")
        best, best_step, best_model = resume["best_source_macro_f1"], resume["best_step"], resume["best_model"]
        if generator is not None:
            generator.set_state(resume["shuffle_rng"].cpu())
        validation_loader.generator.set_state(resume["validation_rng"].cpu())
        recover_log(output / "metrics.jsonl", start)
        atomic_save({"model": best_model, "contract": contract, "step": best_step,
                     "best_source_macro_f1": best}, output / "best.pt")
        restore_rng(resume["rng"])
    with tqdm(range(start + 1, config["steps"] + 1), total=config["steps"],
              initial=start, desc=f"Run {config['run']}", unit="step",
              dynamic_ncols=True, disable=None) as progress:
        for step in progress:
            sb, tb = next(source), next(target)
            if step == 1:
                model.eval()
                with torch.no_grad():
                    original = model.source(sb["image"].to(device))[1]
                    torch.testing.assert_close(forward(model, sb, device)[0]["logits"], original)
            model.train()
            for module in model.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
            optimizer.zero_grad(set_to_none=True)
            result, _, changed, eligible = forward(model, sb, device, generator)
            ce = F.cross_entropy(result["logits"], sb["label"].to(device))
            alignment = ce.new_zeros(())
            if config["run"] in {"B", "D"}:
                devices = [device.index or 0] if device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(42 + step)
                    tr, _, c, e = forward(model, tb, device, generator)
                changed += c
                eligible += e
                alignment = coral(result["z"], tr["z"])
            weighted = config["lambda_align"] * alignment
            loss = ce + weighted
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"),
                                                      error_if_nonfinite=True)
            encoder_gradient = torch.linalg.vector_norm(torch.stack([
                p.grad.detach().norm() for p in model.source.backbone.parameters()
                if p.grad is not None
            ]))
            learning_rate = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            record = {"step": step, "ce": ce.item(), "coral": alignment.item(),
                      "learning_rate": learning_rate, "next_learning_rate": scheduler.get_last_lr()[0],
                      "source_samples_seen": source.consumed * config["batch_size"],
                      "target_samples_seen": target.consumed * config["batch_size"],
                      "source_batch_hash": batch_hash(sb["id"]),
                      "target_batch_hash": batch_hash(tb["id"]),
                      "weighted_coral": weighted.item(), "gradient_norm": float(gradient),
                      "encoder_gradient_norm": float(encoder_gradient),
                      "residual_norm": float((result["z"] - result["g"]).detach().norm(dim=1).mean()),
                      "shuffle_changed": changed, "shuffle_eligible": eligible}
            progress.set_postfix(ce=f"{record['ce']:.4f}", coral=f"{record['coral']:.4g}",
                                 lr=f"{learning_rate:.2g}", refresh=False)
            if step % config["validation_interval"] == 0 or step == config["steps"]:
                metrics = evaluate(model, validation_loader, device)
                record["source_validation"] = metrics
                improved = metrics["macro_f1"] > best
                best = max(best, metrics["macro_f1"])
                if improved:
                    best_step = step
                    best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                record.update(best_step=best_step, best_source_macro_f1=best)
                tqdm.write(
                    f"[{config['run']}] step {step}/{config['steps']} | "
                    f"CE {record['ce']:.4f} | CORAL {record['coral']:.4g} | "
                    f"val Macro-F1 {metrics['macro_f1']:.4f} | "
                    f"val Acc {metrics['accuracy']:.4f} | "
                    f"best {best:.4f} @ step {best_step}"
                )
            with (output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
                stream.flush()
            if step % config["validation_interval"] == 0 or step == config["steps"]:
                checkpoint = {"schema_version": 2, "model": model.state_dict(), "contract": contract,
                              "step": step, "optimizer": optimizer.state_dict(),
                              "scheduler": scheduler.state_dict(), "rng": rng_state(),
                              "shuffle_rng": generator.get_state() if generator is not None else None,
                              "validation_rng": validation_loader.generator.get_state(),
                              "source_stream": source.state_dict(), "target_stream": target.state_dict(),
                              "best_source_macro_f1": best, "best_step": best_step, "best_model": best_model}
                atomic_save(checkpoint, output / "last.pt")
                atomic_save({"model": best_model, "contract": contract, "step": best_step,
                             "best_source_macro_f1": best}, output / "best.pt")
    summary = {"completed_step": config["steps"], "selected_step": best_step,
               "selection_metric": "source_validation_macro_f1", "selected_score": best,
               "source_samples_seen": source.consumed * config["batch_size"],
               "target_samples_seen": target.consumed * config["batch_size"]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
