from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "smol-muse-glimmer-matplotlib"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _now() -> str:
    return datetime.now(UTC).isoformat()


class TrainingMonitor:
    """Durable JSONL, state, and plot artifacts consumed by the dashboard."""

    def __init__(
        self,
        run_dir: Path,
        model_parameters: int,
        total_steps: int,
        run_metadata: dict | None = None,
    ) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = run_dir / "metrics.jsonl"
        self.state_path = run_dir / "dashboard_state.json"
        self.plot_path = run_dir / "loss.png"
        self.train_points: list[tuple[int, float]] = []
        self.validation_points: list[tuple[int, float]] = []
        self.state = {
            "model": "smol-muse-glimmer",
            "status": "running",
            "message": "Training process connected.",
            "updated_at": _now(),
            "model_parameters": model_parameters,
            "total_steps": total_steps,
            "step": None,
            "progress": 0.0,
            "train_loss": None,
            "validation_loss": None,
            "tokens_per_second": None,
            "vram_gib": None,
            "learning_rate": None,
            "gradient_norm": None,
            "sample_prompt": None,
            "sample_text": None,
            "sample_step": None,
            "run_metadata": run_metadata or {},
        }
        self._restore_state()
        self._restore_metrics()
        self._write_state()
        self._draw_plot()

    @staticmethod
    def _atomic_text(path: Path, text: str) -> None:
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)

    def _restore_metrics(self) -> None:
        if not self.metrics_path.exists():
            return
        for line in self.metrics_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("kind") == "train":
                self.train_points.append((record["step"], record["loss"]))
            elif record.get("kind") == "validation":
                self.validation_points.append((record["step"], record["loss"]))

    def _restore_state(self) -> None:
        if not self.state_path.exists():
            return
        try:
            restored = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        if not isinstance(restored, dict):
            return
        protected = {
            "model": self.state["model"],
            "status": "running",
            "message": "Training process connected.",
            "updated_at": self.state["updated_at"],
            "model_parameters": self.state["model_parameters"],
            "total_steps": self.state["total_steps"],
            "run_metadata": self.state["run_metadata"],
        }
        self.state.update(restored)
        self.state.update(protected)

    def _write_state(self) -> None:
        self.state["updated_at"] = _now()
        self._atomic_text(self.state_path, json.dumps(self.state, indent=2) + "\n")

    def _append_metric(self, record: dict) -> None:
        with self.metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def _draw_plot(self) -> None:
        figure, axis = plt.subplots(figsize=(10.5, 4.7), dpi=140)
        figure.patch.set_facecolor("#0d1312")
        axis.set_facecolor("#0d1312")
        if self.train_points:
            steps, losses = zip(*self.train_points)
            axis.plot(steps, losses, color="#e7bd58", linewidth=1.9, label="train")
        if self.validation_points:
            steps, losses = zip(*self.validation_points)
            axis.plot(
                steps,
                losses,
                color="#65c4b7",
                marker="o",
                markersize=3.5,
                linewidth=1.3,
                label="validation",
            )
        axis.set_xlabel("optimizer step", color="#a9a89d")
        axis.set_ylabel("cross-entropy loss", color="#a9a89d")
        axis.grid(color="#26332f", linewidth=0.55, alpha=0.7)
        axis.tick_params(colors="#a9a89d")
        for spine in axis.spines.values():
            spine.set_color("#33403b")
        if self.train_points or self.validation_points:
            axis.legend(frameon=False, labelcolor="#e9e5d9")
        else:
            axis.text(
                0.5,
                0.5,
                "LOSS TRACE WILL BEGIN AT STEP 0",
                color="#69736e",
                ha="center",
                va="center",
                transform=axis.transAxes,
                fontsize=11,
            )
        figure.tight_layout()
        temporary = self.plot_path.with_suffix(".tmp.png")
        figure.savefig(temporary, facecolor=figure.get_facecolor())
        plt.close(figure)
        temporary.replace(self.plot_path)

    def record_train(
        self,
        step: int,
        loss: float,
        learning_rate: float,
        tokens_per_second: float,
        vram_gib: float,
        gradient_norm: float,
    ) -> None:
        record = {
            "kind": "train",
            "step": step,
            "loss": loss,
            "learning_rate": learning_rate,
            "tokens_per_second": tokens_per_second,
            "vram_gib": vram_gib,
            "gradient_norm": gradient_norm,
            "timestamp": _now(),
        }
        self._append_metric(record)
        self.train_points.append((step, loss))
        self.state.update(
            step=step,
            progress=(step + 1) / max(1, self.state["total_steps"]),
            train_loss=loss,
            learning_rate=learning_rate,
            tokens_per_second=tokens_per_second,
            vram_gib=vram_gib,
            gradient_norm=gradient_norm,
        )
        self._draw_plot()
        self._write_state()

    def record_validation(self, step: int, loss: float) -> None:
        self._append_metric(
            {
                "kind": "validation",
                "step": step,
                "loss": loss,
                "timestamp": _now(),
            }
        )
        self.validation_points.append((step, loss))
        self.state.update(step=step, validation_loss=loss)
        self._draw_plot()
        self._write_state()

    def record_sample(self, step: int, prompt: str, text: str) -> None:
        self.state.update(sample_step=step, sample_prompt=prompt, sample_text=text)
        self._write_state()

    def set_status(self, status: str, message: str | None = None) -> None:
        self.state["status"] = status
        if message is not None:
            self.state["message"] = message
        self._write_state()
