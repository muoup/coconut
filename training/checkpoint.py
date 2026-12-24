import random
from dataclasses import asdict

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict

from training.curriculum import Progress


def weights(model):
    return get_peft_model_state_dict(model.adapter, save_embedding_layers=False)


def parameters(model):
    return {**weights(model), **model.feedback.state_dict(prefix="feedback.")}


def snapshot(model):
    return {key: value.detach().to("cpu", copy=True) for key, value in parameters(model).items()}


def restore_weights(model, state):
    if state.keys() != parameters(model).keys():
        raise ValueError("Checkpoint and adapter have different parameters")
    adapter = {k: v for k, v in state.items() if not k.startswith("feedback.")}
    feedback = {k.removeprefix("feedback."): v for k, v in state.items() if k.startswith("feedback.")}
    set_peft_model_state_dict(model.adapter, adapter)
    model.feedback.load_state_dict(feedback)


def save(path, trainer, progress, sampler, recorder, best):
    model = trainer.model
    state = dict(progress=asdict(progress), sampler=sampler.state_dict(), optimizer=trainer.optimizer.state_dict(),
                 scheduler=trainer.scheduler.state_dict() if trainer.scheduler is not None else None,
                 adapter=parameters(model), scale=model.feedback.scale, max_gate=model.feedback.max_gate,
                 best=best, logs=recorder.offsets(),
                 random=random.getstate(), torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state() if model.device.type == "cuda" else None)
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def resume(path, trainer, recorder):
    state = torch.load(path, weights_only=True, map_location="cpu")
    restore_weights(trainer.model, state["adapter"])
    trainer.model.feedback.scale = state["scale"]
    if "max_gate" in state:
        trainer.model.feedback.max_gate = state["max_gate"]
    trainer.optimizer.load_state_dict(state["optimizer"])
    if trainer.scheduler is not None and state.get("scheduler") is not None:
        trainer.scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["random"])
    torch.set_rng_state(state["torch_rng"])
    if trainer.model.device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    recorder.restore(state["logs"])
    return Progress(**state["progress"]), state["sampler"], state["best"]
