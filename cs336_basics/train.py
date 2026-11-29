from cs336_basics import module
from cs336_basics import data_loader
import os
import pathlib
import tyro
import dataclasses
from dataclasses import dataclass, field
import time
import datetime
import torch
import json
import numpy as np
import wandb

@dataclass
class TrainConfig:
    max_lr:float = 1e-3
    min_lr:float | None  = None
    # defaults to 0.1 * max_lr if unset. Cosine schedule is used unless min_lr == max_lr
    num_steps:int = 328_000
    warmup_steps:int  = 16_000
    decay_steps: int | None = None
    # defaults to num_steps
    batch_size: int = 4
    checkpoint_dir: str = "checkpoints"
    checkpoint_steps:int = 10_000
    eval_every_steps: int = 5_000
    eval_batches: int = 32
    wandb_log_steps: int = 200


    def __post_init__(self):
        if self.min_lr is None:
            self.min_lr = self.max_lr * 0.1
        if self.decay_steps is None:
            self.decay_steps = self.num_steps

@dataclass
class ModelConfig:
    vocab_size: int = 10_000
    context_length: int = 256
    d_model: int = 512
    d_ff: int = 1344
    rope_theta: float = 10_000
    num_layers: int  = 4
    num_heads: int = 16

@dataclass
class OptimizerConfig:
    optimizer:str = 'AdamW'
    beta1:float = 0.9
    beta2:float = 0.999
    weight_decay:float = 0.1
    apply_weight_decay_on_rmsnorm:bool = False

    def __post_init__(self)-> None:
        assert self.optimizer == 'AdamW', 'Only AdamW is supported.'

@dataclass
class DataConfig:
    train_path: str
    eval_path: str


@dataclass
class Config:
    data: DataConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    device: str = 'cuda:0'



def main(cfg: Config) -> None:


    base_dir = pathlib.Path(cfg.train.checkpoint_dir)
    base_dir.mkdir(exist_ok=True)  # Creates "checkpoints" if missing, ignores if existing
    start_time = datetime.datetime.now()
    timestamp = start_time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = base_dir / timestamp
    run_dir.mkdir(exist_ok=False)  # Raises FileExistsError if it already exists
    print(f"Created: {run_dir}")
    with open(run_dir/'config.json', 'w') as f:
        json.dump(dataclasses.asdict(cfg), f)
    
    model = module.TransformerLM(vocab_size=cfg.model.vocab_size,
    context_length=cfg.model.context_length,
    num_layers=cfg.model.num_layers,
    d_model=cfg.model.d_model,
    num_heads=cfg.model.num_heads,
    d_ff=cfg.model.d_ff,
    rope_theta=cfg.model.rope_theta,
    device=torch.device(cfg.device),
    dtype=torch.bfloat16)

    if cfg.optimizer.apply_weight_decay_on_rmsnorm:
        parameters = model.parameters()
    else:
        parameters = [{
            'params' : [param for param in model.parameters() if param.ndim > 1],
        }, {
            'params' : [param for param in model.parameters() if param.ndim <= 1],
            'weight_decay' : 0.0,
        }

        ]
    optimizer = module.AdamW(parameters, lr=cfg.train.min_lr, betas=(cfg.optimizer.beta1, cfg.optimizer.beta2), weight_decay=cfg.optimizer.weight_decay)
    train_data = np.memmap(cfg.data.train_path, dtype=np.uint16, mode='r')
    eval_data = np.memmap(cfg.data.eval_path, dtype=np.uint16, mode='r')

    run = wandb.init(name=timestamp, config=dataclasses.asdict(cfg))
    def _eval(step: int):
        _ = model.eval()
        with torch.no_grad():
            eval_loss = torch.zeros((), device=cfg.device)
            for _ in range(cfg.train.eval_batches):
                inputs, targets = data_loader.get_batch(eval_data, cfg.train.batch_size, cfg.model.context_length, cfg.device)
                logits = model(inputs)
                eval_loss+=(module.cross_entropy(logits, targets))
            wandb.log({'eval/loss': eval_loss.item()/cfg.train.eval_batches,
                       'perf/time_m': (datetime.datetime.now() - start_time).total_seconds() / 60.0}, step=step)
        _ = model.train()
    
    _eval(0)
    
    for step in range(1, cfg.train.num_steps + 1):
        lr = module.get_lr(step, cfg.train.min_lr, cfg.train.max_lr, cfg.train.warmup_steps, cfg.train.decay_steps)
        for group in optimizer.param_groups:
            group['lr'] = lr
        
        optimizer.zero_grad()
        inputs, targets = data_loader.get_batch(train_data, cfg.train.batch_size, cfg.model.context_length, cfg.device)
        logits=model(inputs)
        train_loss = module.cross_entropy(logits, targets)
        train_loss.backward()
        optimizer.step()

        if step % cfg.train.wandb_log_steps == 0:
            wandb.log({'train/loss': train_loss.item(),
                        'train/lr': lr,
                        'perf/time_m': (datetime.datetime.now() - start_time).total_seconds() / 60.0}, step=step)
        if step % cfg.train.eval_every_steps == 0:
            _eval(step)

        if step % cfg.train.checkpoint_steps == 0:
            module.save_checkpoint(model, optimizer, step, run_dir/ f'checkpoint_{step}'.pth)

    
    module.save_checkpoint(model, optimizer, step, run_dir/ f'checkpoint_{step}_final'.pth)    
    run.finish()


if __name__ == "__main__":
    tyro.cli(main)