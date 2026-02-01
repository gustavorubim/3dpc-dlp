"""TensorBoard logging with optional wandb support."""

from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


class Logger:
    """Unified logger for TensorBoard and optional wandb."""

    def __init__(
        self,
        log_dir: str | Path = "runs",
        experiment_name: str = "default",
        use_wandb: bool = False,
        wandb_project: str = "pc3d-ssl",
        wandb_config: dict | None = None,
    ):
        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.tb_writer = SummaryWriter(log_dir=str(self.log_dir))
        self.use_wandb = use_wandb
        self.wandb_run = None

        if use_wandb:
            try:
                import wandb

                self.wandb_run = wandb.init(
                    project=wandb_project,
                    name=experiment_name,
                    config=wandb_config or {},
                )
            except ImportError:
                print("wandb not installed, falling back to TensorBoard only")
                self.use_wandb = False

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Log a scalar value."""
        self.tb_writer.add_scalar(tag, value, step)
        if self.use_wandb and self.wandb_run is not None:
            import wandb

            wandb.log({tag: value}, step=step)

    def log_scalars(self, main_tag: str, tag_scalar_dict: dict, step: int) -> None:
        """Log multiple scalars under a main tag."""
        self.tb_writer.add_scalars(main_tag, tag_scalar_dict, step)
        if self.use_wandb and self.wandb_run is not None:
            import wandb

            wandb.log({f"{main_tag}/{k}": v for k, v in tag_scalar_dict.items()}, step=step)

    def log_histogram(self, tag: str, values, step: int) -> None:
        """Log a histogram."""
        self.tb_writer.add_histogram(tag, values, step)

    def log_figure(self, tag: str, figure, step: int) -> None:
        """Log a matplotlib figure."""
        self.tb_writer.add_figure(tag, figure, step)
        if self.use_wandb and self.wandb_run is not None:
            import wandb

            wandb.log({tag: wandb.Image(figure)}, step=step)

    def log_text(self, tag: str, text: str, step: int) -> None:
        """Log text."""
        self.tb_writer.add_text(tag, text, step)

    def close(self) -> None:
        """Close all loggers."""
        self.tb_writer.close()
        if self.use_wandb and self.wandb_run is not None:
            import wandb

            wandb.finish()
