# Ultralytics AGPL-3.0 License - https://ultralytics.com/license
from __future__ import annotations
import csv
import gc
import math
import time
import warnings
from copy import copy, deepcopy
from datetime import datetime
import numpy as np
import torch
from torch import nn, optim
from ultralytics import __version__
from ultralytics.cfg import get_cfg, get_save_dir
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import DEFAULT_CFG, LOGGER, TQDM, YAML, colorstr
from ultralytics.utils.checks import check_amp, check_imgsz, print_args
from ultralytics.utils.torch_utils import (
    EarlyStopping,
    ModelEMA,
    autocast,
    convert_optimizer_state_dict_to_fp16,
    init_seeds,
    one_cycle,
    parse_device,
    select_device,
    strip_optimizer,
    unset_deterministic,
    unwrap_model,
)


class BaseTrainer:
    def __init__(self, cfg=DEFAULT_CFG, overrides=None):
        self.args = get_cfg(cfg, overrides)
        self.args.device = parse_device(self.args.device)
        if "," in self.args.device:
            raise ValueError("Only one CUDA device or CPU is supported.")
        if self.args.batch < 1:
            raise ValueError("batch must be a positive integer.")
        self.device = select_device(self.args.device)
        self.validator = self.metrics = None
        init_seeds(self.args.seed, deterministic=self.args.deterministic)
        self.save_dir = get_save_dir(self.args)
        self.args.name = self.save_dir.name
        self.wdir = self.save_dir / "weights"
        self.wdir.mkdir(parents=True, exist_ok=True)
        self.args.save_dir = str(self.save_dir)
        YAML.save(self.save_dir / "args.yaml", vars(self.args))
        (self.last, self.best) = (self.wdir / "last.pt", self.wdir / "best.pt")
        self.save_period = self.args.save_period
        (self.batch_size, self.epochs, self.start_epoch) = (self.args.batch, self.args.epochs, 0)
        print_args(vars(self.args))
        if self.device.type == "cpu":
            self.args.workers = 0
        self.world_size = 1
        self.model = self.args.model
        self.data = self.get_dataset()
        self.ema = self.lf = self.optimizer = self.scheduler = None
        self.best_fitness = self.fitness = self.loss = self.tloss = None
        self.loss_names = ()
        self.csv = self.save_dir / "results.csv"
        if self.csv.exists():
            self.csv.unlink()
        self.nan_recovery_attempts = 0

    def train(self):
        try:
            self._do_train()
        finally:
            unset_deterministic()

    def _setup_scheduler(self):
        if self.args.cos_lr:
            self.lf = one_cycle(1, self.args.lrf, self.epochs)
        else:
            self.lf = lambda x: max(1 - x / self.epochs, 0) * (1.0 - self.args.lrf) + self.args.lrf
        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lf)

    def _get_warmup_iterations(self, num_batches):
        warmup_epochs = min(self.args.warmup_epochs, max(self.epochs - 1, 0))
        return round(warmup_epochs * num_batches) if warmup_epochs > 0 else 0

    def _build_train_pipeline(self):
        batch_size = self.batch_size // max(self.world_size, 1)
        self.train_loader = self.get_dataloader(self.data["train"], batch_size=batch_size, rank=-1, mode="train")
        final_batch_size = len(self.train_loader.sampler) % self.train_loader.batch_size or self.train_loader.batch_size
        min_imgsz = max(self.stride, int(self.args.imgsz * (1 - self.args.multi_scale))) // self.stride * self.stride
        if min_imgsz < 2 * self.stride and (not self.train_loader.drop_last) and (final_batch_size == 1):
            raise ValueError(
                f"final batch=1 training at imgsz={min_imgsz} gives BatchNorm a single value per channel; change batch, or use imgsz and multi_scale that keep every size >= {2 * self.stride}"
            )
        self.test_loader = self.get_dataloader(
            self.data[self.args.split], batch_size=batch_size * 2, rank=-1, mode="val"
        )
        self.accumulate = max(round(self.args.nbs / self.batch_size), 1)
        weight_decay = self.args.weight_decay * self.batch_size * self.accumulate / self.args.nbs
        self.accumulate = min(self.accumulate, len(self.train_loader) * self.epochs)
        if self.optimizer is None:
            iterations = math.ceil(len(self.train_loader.dataset) / max(self.batch_size, self.args.nbs)) * self.epochs
            self.optimizer = self.build_optimizer(
                model=self.model,
                name=self.args.optimizer,
                lr=self.args.lr0,
                momentum=self.args.momentum,
                decay=weight_decay,
                iterations=iterations,
            )
            self._setup_scheduler()
        else:
            for group in self.optimizer.param_groups:
                if group.get("param_group") == "weight":
                    group["weight_decay"] = weight_decay

    def _setup_train(self):
        self.setup_model()
        self.model = self.model.to(self.device)
        self.set_model_attributes()
        self.stride = max(int(self.model.stride.max()), 32)
        self.args.imgsz = check_imgsz(self.args.imgsz, stride=self.stride, floor=self.stride, max_dim=1)
        self.freeze_layer_names = [".dfl"]
        for name, parameter in self.model.named_parameters():
            if ".dfl" in name:
                parameter.requires_grad = False
        self.amp = bool(self.args.amp and self.device.type == "cuda" and check_amp(self.model))
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.amp)
        self._build_train_pipeline()
        self.validator = self.get_validator()
        self.ema = ModelEMA(self.model)
        self.metrics = dict.fromkeys(self.validator.metrics.keys + self.label_loss_items(prefix="val"), 0.0)
        (self.stopper, self.stop) = (EarlyStopping(patience=self.args.patience), False)
        self.scheduler.last_epoch = -1

    def _do_train(self):
        self._setup_train()
        nb = len(self.train_loader)
        nw = self._get_warmup_iterations(nb)
        last_opt_step = -1
        acc0 = self.accumulate
        self.train_time_start = time.time()
        LOGGER.info(
            f"Using {len(self.train_loader.dataset)} train, {len(self.test_loader.dataset)} val images for fraction={self.args.fraction} at imgsz={self.args.imgsz}\nUsing {self.train_loader.num_workers * (self.world_size or 1)} dataloader workers\nLogging results to {colorstr('bold', self.save_dir)}\nStarting training for "
            + f"{self.epochs} epochs..."
        )
        epoch = self.start_epoch
        mosaic_closed = not self.args.close_mosaic
        self.optimizer.zero_grad()
        self._oom_retries = 0
        while True:
            self.epoch = epoch
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.scheduler.step()
            self._model_train()
            pbar = enumerate(self.train_loader)
            if not mosaic_closed and epoch >= self.epochs - self.args.close_mosaic:
                mosaic_closed = True
                self._close_dataloader_mosaic()
                self.train_loader.reset()
            if self.loss_names:
                LOGGER.info(self.progress_string())
            pbar = TQDM(enumerate(self.train_loader), total=nb)
            self.tloss = None
            for i, batch in pbar:
                ni = i + nb * epoch
                if nw and ni <= nw:
                    xi = [0, nw]
                    self.accumulate = max(1, int(np.interp(ni, xi, [1, acc0]).round()))
                    for x in self.optimizer.param_groups:
                        x["lr"] = float(
                            np.interp(
                                ni,
                                xi,
                                [
                                    self.args.warmup_bias_lr if x.get("param_group") == "bias" else 0.0,
                                    x["initial_lr"] * self.lf(epoch),
                                ],
                            )
                        )
                        if "momentum" in x:
                            x["momentum"] = float(np.interp(ni, xi, [self.args.warmup_momentum, self.args.momentum]))
                do_step = ni - last_opt_step >= self.accumulate
                try:
                    with autocast(self.amp, device=self.device.type):
                        batch = self.preprocess_batch(batch)
                        (loss, self.loss_items) = self.model(batch)
                        self.loss = loss.sum()
                        if not self.loss_names:
                            self.loss_names = tuple(self.loss_items)
                            LOGGER.info(self.progress_string())
                            self.metrics.update(dict.fromkeys(self.label_loss_items(prefix="val"), 0.0))
                        self.tloss = (
                            self.loss_items
                            if self.tloss is None
                            else {k: (self.tloss[k] * i + v) / (i + 1) for (k, v) in self.loss_items.items()}
                        )
                    self.scaler.scale(self.loss).backward()
                except RuntimeError as e:
                    is_oom = "out of memory" in str(e).lower()
                    if not is_oom and (
                        not any(
                            (
                                s in str(e)
                                for s in (
                                    "CUBLAS_STATUS_ALLOC_FAILED",
                                    "CUDNN_STATUS_INTERNAL_ERROR",
                                    "unable to find an engine",
                                )
                            )
                        )
                    ):
                        raise
                    if epoch > self.start_epoch or self._oom_retries >= 3:
                        raise
                    self._oom_retries += 1
                    old_batch = self.train_loader.batch_size
                    self.args.batch = self.batch_size = max(old_batch // 2, 1)
                    error = f"{self.device.type.upper()} out of memory" if is_oom else "CUDA backend memory error"
                    LOGGER.warning(
                        f"{error} with batch={old_batch}. Reducing to batch={self.batch_size} and retrying ({self._oom_retries}/3)."
                    )
                    batch = loss = preds = None
                    self.loss = self.loss_items = self.tloss = None
                    if hasattr(self.train_loader, "close"):
                        self.train_loader.close()
                    self._clear_memory()
                    self._build_train_pipeline()
                    mosaic_closed = not self.args.close_mosaic
                    self.validator.dataloader = self.test_loader
                    self.scheduler.last_epoch = self.start_epoch - 1
                    nb = len(self.train_loader)
                    nw = self._get_warmup_iterations(nb)
                    last_opt_step = -1
                    acc0 = self.accumulate
                    self.optimizer.zero_grad()
                    break
                if do_step:
                    self.optimizer_step()
                    last_opt_step = ni
                loss_length = len(self.tloss)
                pbar.set_description(
                    ("%11s" * 2 + "%11.4g" * (2 + loss_length))
                    % (
                        f"{epoch + 1}/{self.epochs}",
                        f"{self._get_memory():.3g}G",
                        *self.tloss.values(),
                        batch.get("cls", batch["img"]).shape[0],
                        batch["img"].shape[-1],
                    )
                )
                if self.stop:
                    break
            else:
                self._oom_retries = 0
            if self._oom_retries and (not self.stop):
                continue
            if hasattr(unwrap_model(self.model).criterion, "update"):
                unwrap_model(self.model).criterion.update()
            self.lr = {f"lr/pg{ir}": x["lr"] for (ir, x) in enumerate(self.optimizer.param_groups)}
            self.ema.update_attr(self.model, include=["yaml", "nc", "args", "names", "stride", "class_weights"])
            final_epoch = epoch + 1 >= self.epochs
            if self.args.val or final_epoch or self.stopper.possible_stop or self.stop:
                self._clear_memory(0.5)
                (self.metrics, self.fitness) = self.validate()
            if self._handle_nan_recovery(epoch):
                last_opt_step = -1
                self.optimizer.zero_grad()
                continue
            self.nan_recovery_attempts = 0
            self.save_metrics(metrics={**self.label_loss_items(self.tloss), **self.metrics, **self.lr})
            self.stop |= self.stopper(epoch + 1, self.fitness) or final_epoch
            if self.args.save or final_epoch:
                self.save_model()
            t = time.time()
            self._clear_memory(0.5)
            if self.stop:
                break
            epoch += 1
        seconds = time.time() - self.train_time_start
        LOGGER.info(f"\n{epoch - self.start_epoch + 1} epochs completed in {seconds / 3600:.3f} hours.")
        self.final_eval()
        self._clear_memory()
        for loader in (self.train_loader, self.test_loader):
            if hasattr(loader, "close"):
                loader.close()

    def _get_memory(self, fraction=False):
        if self.device.type != "cuda":
            return 0.0
        reserved = torch.cuda.memory_reserved(self.device)
        return reserved / torch.cuda.get_device_properties(self.device).total_memory if fraction else reserved / 2**30

    def _clear_memory(self, threshold=None):
        if threshold and self._get_memory(fraction=True) <= threshold:
            return
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def read_results_csv(self):
        if not self.csv.exists():
            return {}
        with self.csv.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        return {key: [float(row[key]) for row in rows] for key in rows[0]} if rows else {}

    def _model_train(self):
        self.model.train()
        for n, m in self.model.named_modules():
            if any(filter(lambda f: f in n, self.freeze_layer_names)) and isinstance(m, nn.BatchNorm2d):
                m.eval()

    def save_model(self):
        import io

        ema = self.ema.ema
        if not all((torch.isfinite(v).all() for v in ema.state_dict().values() if isinstance(v, torch.Tensor))):
            model_sd = unwrap_model(self.model).state_dict()
            for k, v in ema.state_dict().items():
                if isinstance(v, torch.Tensor) and (not torch.isfinite(v).all()) and torch.isfinite(model_sd[k]).all():
                    v.copy_(model_sd[k])
        ema = deepcopy(ema).half().to(memory_format=torch.contiguous_format)
        if hasattr(ema, "criterion"):
            ema.criterion = None
        for v in ema.state_dict().values():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                torch.nan_to_num_(v)
        buffer = io.BytesIO()
        torch.save(
            {
                "epoch": self.epoch,
                "best_fitness": self.best_fitness,
                "stopper": {"best_fitness": self.stopper.best_fitness, "best_epoch": self.stopper.best_epoch},
                "model": None,
                "ema": ema,
                "updates": self.ema.updates,
                "optimizer": convert_optimizer_state_dict_to_fp16(deepcopy(self.optimizer.state_dict())),
                "scaler": self.scaler.state_dict(),
                "train_args": vars(self.args),
                "train_metrics": {**self.metrics, "fitness": self.fitness},
                "train_results": self.read_results_csv(),
                "date": datetime.now().astimezone().isoformat(),
                "version": __version__,
                "license": "AGPL-3.0 (https://ultralytics.com/license)",
                "docs": "https://docs.ultralytics.com",
            },
            buffer,
        )
        serialized_ckpt = buffer.getvalue()
        self.wdir.mkdir(parents=True, exist_ok=True)
        self.last.write_bytes(serialized_ckpt)
        if self.best_fitness == self.fitness:
            self.best.write_bytes(serialized_ckpt)
        if self.save_period > 0 and self.epoch % self.save_period == 0:
            (self.wdir / f"epoch{self.epoch}.pt").write_bytes(serialized_ckpt)
        return True

    def get_dataset(self):
        return check_det_dataset(self.args.data, split=self.args.split)

    def setup_model(self):
        if isinstance(self.model, torch.nn.Module):
            return
        if not str(self.model).lower().endswith((".yaml", ".yml")):
            raise ValueError("Training starts from a model YAML without pretrained weights.")
        self.model = self.get_model(cfg=self.model)

    def optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        self.ema.update(self.model)

    def validate(self):
        metrics = self.validator(self)
        if metrics is None:
            return (None, None)
        fitness = metrics.pop("fitness", -self.loss.detach().cpu().numpy())
        if self.best_fitness is None or self.best_fitness < fitness:
            self.best_fitness = fitness
        return (metrics, fitness)

    def label_loss_items(self, loss_items=None, prefix="train"):
        if loss_items is None:
            return [f"{prefix}/{x}" for x in self.loss_names]
        return {f"{prefix}/{k}": round(float(v), 5) for (k, v) in loss_items.items()}

    def save_metrics(self, metrics):
        (keys, vals) = (list(metrics.keys()), list(metrics.values()))
        n = len(metrics) + 2
        t = time.time() - self.train_time_start
        self.csv.parent.mkdir(parents=True, exist_ok=True)
        s = "" if self.csv.exists() else ("%s," * n % ("epoch", "time", *keys)).rstrip(",") + "\n"
        with open(self.csv, "a", encoding="utf-8") as f:
            f.write(s + ("%.6g," * n % (self.epoch + 1, t, *vals)).rstrip(",") + "\n")

    def final_eval(self):
        model = self.best if self.best.exists() else None
        ckpt = strip_optimizer(self.last) if self.last.exists() else {}
        if model:
            strip_optimizer(self.best, updates={"train_results": ckpt.get("train_results")})
        if model:
            LOGGER.info(f"\nValidating {model}...")
            self.metrics = self.validator(model=model)
            self.metrics.pop("fitness", None)

    def _load_checkpoint_state(self, ckpt):
        if ckpt.get("optimizer") is not None:
            for saved, group in zip(ckpt["optimizer"]["param_groups"], self.optimizer.param_groups):
                saved["fused"] = group.get("fused")
            self.optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scaler"):
            self.scaler.load_state_dict(ckpt["scaler"])
        if self.ema and ckpt.get("ema"):
            self.ema = ModelEMA(self.model)
            self.ema.ema.load_state_dict(ckpt["ema"].float().state_dict())
            self.ema.updates = ckpt["updates"]
        self.best_fitness = ckpt.get("best_fitness")
        self.stopper.__dict__.update(ckpt.get("stopper") or {})

    def _handle_nan_recovery(self, epoch):
        loss_nan = self.loss is not None and (not self.loss.isfinite())
        fitness_nan = self.fitness is not None and (not np.isfinite(self.fitness))
        corrupted = loss_nan or fitness_nan
        reason = "Loss NaN/Inf" if loss_nan else "Fitness NaN/Inf"
        if not corrupted:
            return False
        if epoch == self.start_epoch:
            LOGGER.warning(f"{reason} detected but can not recover from last.pt...")
            return False
        if not self.last.exists():
            raise RuntimeError(f"{reason} detected but no valid last.pt is available for recovery")
        self.nan_recovery_attempts += 1
        if self.nan_recovery_attempts > 3:
            raise RuntimeError(f"Training failed: NaN persisted for {self.nan_recovery_attempts} epochs")
        LOGGER.warning(f"{reason} detected (attempt {self.nan_recovery_attempts}/3), recovering from last.pt...")
        self._model_train()
        (_, ckpt) = load_checkpoint(self.last)
        ema = ckpt["ema"].float()
        ema_state = ema.state_dict()
        if not all((torch.isfinite(v).all() for v in ema_state.values() if isinstance(v, torch.Tensor))):
            raise RuntimeError(f"Checkpoint {self.last} is corrupted with NaN/Inf weights")
        model = unwrap_model(self.model)
        model.load_state_dict(ema_state)
        self._load_checkpoint_state(ckpt)
        del ckpt, ema, ema_state
        self.scheduler.last_epoch = epoch - 1
        return True

    def _close_dataloader_mosaic(self):
        if hasattr(self.train_loader.dataset, "mosaic"):
            self.train_loader.dataset.mosaic = False
        if hasattr(self.train_loader.dataset, "close_mosaic"):
            LOGGER.info("Closing dataloader mosaic")
            self.train_loader.dataset.close_mosaic(hyp=copy(self.args))

    def build_optimizer(self, model, name="AdamW", lr=0.002, momentum=0.9, decay=0.0005, iterations=0):
        if name != "AdamW":
            raise ValueError("Only AdamW is supported.")
        groups = [[], [], []]
        norms = tuple((v for (k, v) in nn.__dict__.items() if "Norm" in k))
        for module in model.modules():
            for key, parameter in module.named_parameters(recurse=False):
                groups[2 if key == "bias" else 1 if isinstance(module, norms) else 0].append(parameter)
        optimizer = optim.AdamW(
            [
                {"params": groups[0], "weight_decay": decay, "param_group": "weight"},
                {"params": groups[1], "weight_decay": 0.0, "param_group": "bn"},
                {"params": groups[2], "weight_decay": 0.0, "param_group": "bias"},
            ],
            lr=lr,
            betas=(momentum, 0.999),
        )
        return optimizer
