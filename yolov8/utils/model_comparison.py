import logging
import os
from pathlib import Path
from typing import Dict, Any, Optional

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


class ModelComparisonVisualizer:
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)

    def compare_models_metrics(self, comparison_results: Dict[str, Any]) -> Optional[str]:
        if not MATPLOTLIB_AVAILABLE:
            self.logger.warning("matplotlib is not installed, cannot generate comparison charts.")
            return None
        
        try:
            models = comparison_results.get("models", [])
            if not models:
                return None
                
            model_names = [m["model_name"] for m in models]
            mAP50 = [m["metrics"]["mAP50"] for m in models]
            mAP50_95 = [m["metrics"]["mAP50-95"] for m in models]

            x = np.arange(len(model_names))
            width = 0.35

            fig, ax = plt.subplots(figsize=(10, 6))
            rects1 = ax.bar(x - width/2, mAP50, width, label='mAP@50')
            rects2 = ax.bar(x + width/2, mAP50_95, width, label='mAP@50-95')

            ax.set_ylabel('Scores')
            ax.set_title('Model Performance Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(model_names)
            ax.legend()
            ax.set_ylim([0, 1.1])

            out_dir = Path("runs/evaluation")
            out_dir.mkdir(parents=True, exist_ok=True)
            chart_path = out_dir / "models_comparison_bar.png"
            plt.savefig(chart_path)
            plt.close()
            return str(chart_path)
        except Exception as e:
            self.logger.warning(f"Failed to generate bar chart: {e}")
            return None

    def compare_models_radar(self, comparison_results: Dict[str, Any]) -> Optional[str]:
        if not MATPLOTLIB_AVAILABLE:
            return None
            
        try:
            models = comparison_results.get("models", [])
            if not models:
                return None

            categories = ['mAP50', 'mAP50-95', 'Speed(Hz)']
            num_vars = len(categories)
            angles = [n / float(num_vars) * 2 * np.pi for n in range(num_vars)]
            angles += angles[:1]

            fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
            
            # Prepare data
            # To plot relative speed, we use 1000/inference_ms
            max_speed = max(1000.0 / m["speed"]["inference"] for m in models) if models else 1
            if max_speed == 0:
                max_speed = 1
                
            for m in models:
                values = [
                    m["metrics"]["mAP50"],
                    m["metrics"]["mAP50-95"],
                    min((1000.0 / m["speed"]["inference"]) / max_speed, 1.0) # Normalized speed
                ]
                values += values[:1]
                ax.plot(angles, values, linewidth=2, linestyle='solid', label=m["model_name"])
                ax.fill(angles, values, alpha=0.1)

            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(categories)
            ax.set_ylim([0, 1.05])
            plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

            out_dir = Path("runs/evaluation")
            out_dir.mkdir(parents=True, exist_ok=True)
            radar_path = out_dir / "models_comparison_radar.png"
            plt.savefig(radar_path)
            plt.close()
            return str(radar_path)
        except Exception as e:
            self.logger.warning(f"Failed to generate radar chart: {e}")
            return None


def create_comparison_visualizer(logger: Optional[logging.Logger] = None) -> ModelComparisonVisualizer:
    return ModelComparisonVisualizer(logger)
