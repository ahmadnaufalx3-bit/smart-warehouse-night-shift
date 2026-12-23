"""Sistem Logika Fuzzy Mamdani untuk menentukan prioritas pengambilan barang."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

from environment import ItemTarget


class PriorityFuzzySystem:
    """Fuzzy 2-input (deadline_sisa, sensitivitas) -> 1-output (prioritas), 9 aturan."""

    def __init__(self) -> None:
        # Universe of discourse
        self.deadline = ctrl.Antecedent(np.arange(0, 24.1, 0.1), "deadline_sisa")
        self.sensitivitas = ctrl.Antecedent(np.arange(0, 10.1, 0.1), "sensitivitas")
        self.prioritas = ctrl.Consequent(np.arange(0, 100.1, 0.5), "prioritas")

        # Himpunan fuzzy Input 1: Sisa Waktu Deadline (0..24 jam)
        self.deadline["mendesak"] = fuzz.trapmf(self.deadline.universe, [0, 0, 4, 8])
        self.deadline["sedang"] = fuzz.trimf(self.deadline.universe, [5, 12, 19])
        self.deadline["longgar"] = fuzz.trapmf(self.deadline.universe, [16, 20, 24, 24])

        # Himpunan fuzzy Input 2: Tingkat Sensitivitas / Kerapuhan (0..10)
        self.sensitivitas["rendah"] = fuzz.trapmf(self.sensitivitas.universe, [0, 0, 2, 4])
        self.sensitivitas["sedang"] = fuzz.trimf(self.sensitivitas.universe, [3, 5, 7])
        self.sensitivitas["tinggi"] = fuzz.trapmf(self.sensitivitas.universe, [6, 8, 10, 10])

        # Himpunan fuzzy Output: Skor Prioritas Pengambilan (0..100)
        self.prioritas["rendah"] = fuzz.trapmf(self.prioritas.universe, [0, 0, 20, 45])
        self.prioritas["sedang"] = fuzz.trimf(self.prioritas.universe, [30, 50, 70])
        self.prioritas["tinggi"] = fuzz.trapmf(self.prioritas.universe, [55, 80, 100, 100])

        # 9 aturan (mencakup seluruh kombinasi 3 x 3 himpunan masukan)
        self.rules = [
            ctrl.Rule(self.deadline["mendesak"] & self.sensitivitas["tinggi"], self.prioritas["tinggi"]),
            ctrl.Rule(self.deadline["mendesak"] & self.sensitivitas["sedang"], self.prioritas["tinggi"]),
            ctrl.Rule(self.deadline["mendesak"] & self.sensitivitas["rendah"], self.prioritas["sedang"]),
            ctrl.Rule(self.deadline["sedang"] & self.sensitivitas["tinggi"], self.prioritas["tinggi"]),
            ctrl.Rule(self.deadline["sedang"] & self.sensitivitas["sedang"], self.prioritas["sedang"]),
            ctrl.Rule(self.deadline["sedang"] & self.sensitivitas["rendah"], self.prioritas["rendah"]),
            ctrl.Rule(self.deadline["longgar"] & self.sensitivitas["tinggi"], self.prioritas["sedang"]),
            ctrl.Rule(self.deadline["longgar"] & self.sensitivitas["sedang"], self.prioritas["rendah"]),
            ctrl.Rule(self.deadline["longgar"] & self.sensitivitas["rendah"], self.prioritas["rendah"]),
        ]

        self.control_system = ctrl.ControlSystem(self.rules)

    def evaluate(self, deadline_sisa: float, sensitivitas: float) -> Tuple[float, str]:
        """Menghitung skor prioritas (0..100) dan label linguistiknya."""
        d_val = float(np.clip(deadline_sisa, 0.0, 24.0))
        s_val = float(np.clip(sensitivitas, 0.0, 10.0))

        sim = ctrl.ControlSystemSimulation(self.control_system)
        sim.input["deadline_sisa"] = d_val
        sim.input["sensitivitas"] = s_val
        sim.compute()

        score = float(sim.output["prioritas"])
        if score >= 65.0:
            label = "Tinggi"
        elif score >= 38.0:
            label = "Sedang"
        else:
            label = "Rendah"
        return score, label

    def evaluate_items(self, items: List[ItemTarget]) -> Dict[str, Tuple[float, str]]:
        return {
            item.item_id: self.evaluate(item.deadline_sisa, item.sensitivitas)
            for item in items
        }

    def save_membership_plots(self, output_path: str | Path) -> Path:
        """Menyimpan grafik fungsi keanggotaan 2 input dan 1 output."""
        fig, axes = plt.subplots(3, 1, figsize=(8.5, 8.2))
        fig.suptitle("Fungsi Keanggotaan Sistem Logika Fuzzy Prioritas Gudang", fontsize=13, fontweight="bold")

        # Input 1: deadline_sisa
        u_d = self.deadline.universe
        axes[0].plot(u_d, self.deadline["mendesak"].mf, "r", linewidth=2, label="Mendesak")
        axes[0].plot(u_d, self.deadline["sedang"].mf, "orange", linewidth=2, label="Sedang")
        axes[0].plot(u_d, self.deadline["longgar"].mf, "g", linewidth=2, label="Longgar")
        axes[0].set_title("Input 1: Sisa Waktu Deadline (jam)")
        axes[0].set_ylabel("Derajat Keanggotaan")
        axes[0].set_ylim(-0.05, 1.05)
        axes[0].legend(loc="right")
        axes[0].grid(alpha=0.3)

        # Input 2: sensitivitas
        u_s = self.sensitivitas.universe
        axes[1].plot(u_s, self.sensitivitas["rendah"].mf, "g", linewidth=2, label="Rendah")
        axes[1].plot(u_s, self.sensitivitas["sedang"].mf, "orange", linewidth=2, label="Sedang")
        axes[1].plot(u_s, self.sensitivitas["tinggi"].mf, "r", linewidth=2, label="Tinggi")
        axes[1].set_title("Input 2: Tingkat Sensitivitas / Kerapuhan Barang (0-10)")
        axes[1].set_ylabel("Derajat Keanggotaan")
        axes[1].set_ylim(-0.05, 1.05)
        axes[1].legend(loc="right")
        axes[1].grid(alpha=0.3)

        # Output: prioritas
        u_p = self.prioritas.universe
        axes[2].plot(u_p, self.prioritas["rendah"].mf, "g", linewidth=2, label="Rendah")
        axes[2].plot(u_p, self.prioritas["sedang"].mf, "orange", linewidth=2, label="Sedang")
        axes[2].plot(u_p, self.prioritas["tinggi"].mf, "r", linewidth=2, label="Tinggi")
        axes[2].set_title("Output: Skor Prioritas Pengambilan (0-100)")
        axes[2].set_xlabel("Nilai Variabel")
        axes[2].set_ylabel("Derajat Keanggotaan")
        axes[2].set_ylim(-0.05, 1.05)
        axes[2].legend(loc="right")
        axes[2].grid(alpha=0.3)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
        plt.close(fig)
        return out
