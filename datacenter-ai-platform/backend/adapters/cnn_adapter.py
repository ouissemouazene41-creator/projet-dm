"""
Adapter for the existing CNN Thermal Monitoring agent
(projet-dm/Datacenter_Energy_Efficiency).

Loads the pre-trained OptimizedThermalCNN checkpoint directly without modifying
any original agent files.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

REPO_ROOT = Path(r"C:\Users\HP\.gemini\antigravity\scratch\projet-dm")
CNN_DIR = REPO_ROOT / "Datacenter_Energy_Efficiency"

if str(CNN_DIR) not in sys.path:
    sys.path.insert(0, str(CNN_DIR))

from cnn_model_improved import OptimizedThermalCNN  # noqa: E402
from preprocessing_improved import CLASS_NAMES  # noqa: E402


SCENARIO_TO_CLASS_INDEX = {
    "optimal": 0,
    "nominal": 1,
    "hotspot": 2,
    "critical": 3,
    "high_load": 2,
    "overcooling": 0,
}


class CNNThermalAdapter:
    """Inference wrapper around the pre-trained OptimizedThermalCNN model."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_path = CNN_DIR / "saved_model_improved" / "best_optimized_thermal_cnn.pth"
        self.data_path = CNN_DIR / "dataset" / "improved_thermal_maps.npz"
        self.metrics_path = CNN_DIR / "results_improved" / "metrics" / "test_metrics.json"

        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        self.model_cfg = checkpoint["model_config"]
        self.class_names: List[str] = checkpoint.get("class_names", CLASS_NAMES)
        self.norm_stats = checkpoint["norm_stats"]
        self.mean = np.asarray(self.norm_stats["mean"], dtype=np.float32).reshape(2, 1, 1)
        self.std = np.asarray(self.norm_stats["std"], dtype=np.float32).reshape(2, 1, 1)

        self.model = OptimizedThermalCNN(**self.model_cfg).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        loaded = np.load(self.data_path)
        self.X_test = loaded["X_test"]  # shape: (N, 2, 16, 16)
        self.y_test = loaded["y_test"]

        with open(self.metrics_path, "r", encoding="utf-8") as f:
            self.test_metrics = json.load(f)

        # Index samples per class for scenario-based live inspection
        self.class_indices: Dict[int, np.ndarray] = {
            c: np.where(self.y_test == c)[0] for c in range(len(self.class_names))
        }

    def predict_sample(
        self,
        scenario: str = "nominal",
        sample_index: Optional[int] = None,
        temp_offset: float = 0.0,
    ) -> Dict[str, Any]:
        target_cls = SCENARIO_TO_CLASS_INDEX.get(scenario, 1)
        candidates = self.class_indices.get(target_cls, np.array([0]))

        if sample_index is None:
            idx = int(candidates[0])
        else:
            idx = int(candidates[sample_index % len(candidates)])

        raw_map = self.X_test[idx].copy().astype(np.float32)  # (2, 16, 16)
        # Preserve original test sample without artificial perturbation

        norm_map = (raw_map - self.mean) / self.std
        tensor = torch.tensor(norm_map, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        temp_grid = raw_map[0]  # 16x16 temperature in °C
        humidity_grid = raw_map[1]  # 16x16 relative humidity in %

        max_pos = np.unravel_index(int(np.argmax(temp_grid)), temp_grid.shape)
        hotspot_cells = int(np.sum(temp_grid >= 27.0))
        critical_cells = int(np.sum(temp_grid >= 32.0))

        return {
            "agent": "CNN Thermal Monitor",
            "model_name": self.test_metrics.get("model_name", "OptimizedThermalCNN"),
            "checkpoint": str(self.model_path.name),
            "data_provenance": {
                "is_original_model": True,
                "is_original_weights": True,
                "is_original_dataset": True,
                "source_label": "Original Pre-trained Weights + Historical Test Sample (improved_thermal_maps.npz)",
            },
            "sample_index": idx,
            "true_class_index": int(self.y_test[idx]),
            "predicted_class_index": pred_idx,
            "predicted_class": self.class_names[pred_idx],
            "confidence": round(float(probs[pred_idx]) * 100.0, 2),
            "probabilities": [
                {
                    "class_index": i,
                    "label": self.class_names[i],
                    "probability": round(float(probs[i]) * 100.0, 2),
                }
                for i in range(len(self.class_names))
            ],
            "thermal_stats": {
                "min_temp_c": round(float(np.min(temp_grid)), 2),
                "mean_temp_c": round(float(np.mean(temp_grid)), 2),
                "max_temp_c": round(float(np.max(temp_grid)), 2),
                "mean_humidity_pct": round(float(np.mean(humidity_grid)), 2),
                "hotspot_location": {"row": int(max_pos[0]), "col": int(max_pos[1])},
                "hotspot_cells_count": hotspot_cells,
                "critical_cells_count": critical_cells,
            },
            "temperature_grid": np.round(temp_grid, 2).tolist(),
            "humidity_grid": np.round(humidity_grid, 2).tolist(),
            "severity": (
                "critical"
                if pred_idx == 3
                else "warning"
                if pred_idx == 2
                else "info"
                if pred_idx == 0
                else "normal"
            ),
        }

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "name": "OptimizedThermalCNN (2D Residual CNN + Dual GAP/GMP)",
            "source_branch": "cnn-datacenter-energy",
            "source_file": "Datacenter_Energy_Efficiency/cnn_model_improved.py",
            "checkpoint": str(self.model_path),
            "status": "loaded",
            "data_provenance": {
                "is_original_model": True,
                "is_original_weights": True,
                "is_original_dataset": True,
                "source_label": "Original Pre-trained Weights + Historical Test Sample (improved_thermal_maps.npz)",
            },
            "num_parameters": self.test_metrics.get("num_parameters", self.model.count_parameters()),
            "input_shape": [2, 16, 16],
            "classes": self.class_names,
            "metrics": {
                "train_accuracy": round(self.test_metrics["train_accuracy"] * 100, 2),
                "val_accuracy": round(self.test_metrics["val_accuracy"] * 100, 2),
                "test_accuracy": round(self.test_metrics["test_accuracy"] * 100, 2),
                "macro_f1": round(self.test_metrics["macro_f1_score"] * 100, 2),
                "macro_precision": round(self.test_metrics["macro_precision"] * 100, 2),
                "macro_recall": round(self.test_metrics["macro_recall"] * 100, 2),
                "best_epoch": self.test_metrics.get("best_epoch"),
                "confusion_matrix": self.test_metrics.get("confusion_matrix"),
                "classification_report": self.test_metrics.get("classification_report"),
            },
        }
