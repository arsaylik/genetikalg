from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Proje dosya yollarini ve veri seti alanlarini tek yerde tutuyoruz.
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "Soil-Climate-data.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"
TARGET_COLUMN = "Compatible"
# Her gen bu listedeki tek bir ozellige karsilik gelir.
FEATURE_COLUMNS = [
    "Crop_Type",
    "Soil_Type",
    "Farm_Size_Acres",
    "Irrigation_Available",
    "Soil_pH",
    "Soil_Nitrogen",
    "Soil_Organic_Matter",
    "Temperature",
    "Rainfall",
    "Humidity",
]
CATEGORICAL_COLUMNS = {"Crop_Type", "Soil_Type"}


@dataclass
class GAConfig:
    # Genetik algoritma parametrelerini tek yerde topluyoruz.
    population_size: int = 24
    generations: int = 20
    crossover_rate: float = 0.85
    mutation_rate: float = 0.10
    elite_size: int = 2
    tournament_size: int = 3
    cv_folds: int = 4
    test_size: float = 0.20
    seed: int = 42


class SoilQualityGA:
    def __init__(self, df: pd.DataFrame, config: GAConfig) -> None:
        self.df = df.copy()
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.output_dir = OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fitness_cache: dict[tuple[int, ...], dict[str, Any]] = {}
        self.demo_operation: dict[str, Any] | None = None
        self.best_record: dict[str, Any] | None = None

        # X: giris ozellikleri, y: tahmin edilmek istenen sinif.
        X = self.df[FEATURE_COLUMNS]
        y = self.df[TARGET_COLUMN]
        # Veri setini egitim ve test olarak ayiriyoruz.
        (
            self.X_train,
            self.X_test,
            self.y_train,
            self.y_test,
        ) = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.seed,
            stratify=y,
        )
        self.cv = StratifiedKFold(
            n_splits=self.config.cv_folds,
            shuffle=True,
            random_state=self.config.seed,
        )

    def initialize_population(self) -> np.ndarray:
        # Ilk populasyon rastgele 0/1 genlerden olusur.
        population = self.rng.integers(
            0,
            2,
            size=(self.config.population_size, len(FEATURE_COLUMNS)),
            dtype=np.int8,
        )
        # Ilk bireyi tum ozellikler secili olacak sekilde sabitliyoruz.
        population[0] = np.ones(len(FEATURE_COLUMNS), dtype=np.int8)
        for chromosome in population:
            self._ensure_valid_chromosome(chromosome)
        return population

    def _ensure_valid_chromosome(self, chromosome: np.ndarray) -> None:
        # Hic ozellik secmeyen kromozomlari gecersiz sayip duzeltiyoruz.
        if chromosome.sum() == 0:
            random_gene = int(self.rng.integers(0, len(chromosome)))
            chromosome[random_gene] = 1

    def selected_features(self, chromosome: np.ndarray) -> list[str]:
        # 1 olan genler secilen ozellikleri temsil eder.
        return [
            feature
            for feature, gene_value in zip(FEATURE_COLUMNS, chromosome)
            if int(gene_value) == 1
        ]

    def build_pipeline(self, selected_features: list[str]) -> Pipeline:
        # Secilen ozellikleri kategorik ve sayisal olarak ayiriyoruz.
        categorical = [col for col in selected_features if col in CATEGORICAL_COLUMNS]
        numeric = [col for col in selected_features if col not in CATEGORICAL_COLUMNS]

        transformers: list[tuple[str, Pipeline, list[str]]] = []
        if categorical:
            transformers.append(
                (
                    "categorical",
                    Pipeline(
                        steps=[
                            (
                                "onehot",
                                OneHotEncoder(
                                    handle_unknown="ignore",
                                    sparse_output=False,
                                ),
                            )
                        ]
                    ),
                    categorical,
                )
            )
        if numeric:
            transformers.append(
                (
                    "numeric",
                    Pipeline(steps=[("scaler", StandardScaler())]),
                    numeric,
                )
            )

        # Kategorik alanlarda one-hot, sayisal alanlarda standardizasyon uygulaniyor.
        preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
        # GA sadece ozellik seciyor; siniflandirmayi lojistik regresyon yapiyor.
        model = LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            max_iter=2000,
            random_state=self.config.seed,
        )
        return Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    def evaluate_chromosome(self, chromosome: np.ndarray) -> dict[str, Any]:
        key = tuple(int(value) for value in chromosome)
        # Ayni kromozomu tekrar hesaplamamak icin onbellek kullaniyoruz.
        if key in self.fitness_cache:
            return self.fitness_cache[key]

        selected_features = self.selected_features(chromosome)
        if not selected_features:
            record = {
                "chromosome": chromosome.copy(),
                "selected_features": [],
                "selected_count": 0,
                "mean_f1": 0.0,
                "mean_balanced_accuracy": 0.0,
                "sparsity_bonus": 0.0,
                "fitness": 0.0,
            }
            self.fitness_cache[key] = record
            return record

        pipeline = self.build_pipeline(selected_features)
        # Uygunluk skoru tek bir bolunmeye degil, capraz dogrulamaya dayanir.
        scores = cross_validate(
            pipeline,
            self.X_train[selected_features],
            self.y_train,
            cv=self.cv,
            scoring={"f1": "f1", "balanced_acc": "balanced_accuracy"},
            n_jobs=1,
        )
        mean_f1 = float(np.mean(scores["test_f1"]))
        mean_balanced_accuracy = float(np.mean(scores["test_balanced_acc"]))
        # Daha az ozellik kullanan cozumleri odullendirmek icin bonus ekliyoruz.
        sparsity_bonus = 1.0 - (len(selected_features) / len(FEATURE_COLUMNS))
        # Son uygunluk: performans + sadelik dengesi.
        fitness = (
            0.65 * mean_f1
            + 0.25 * mean_balanced_accuracy
            + 0.10 * sparsity_bonus
        )

        record = {
            "chromosome": chromosome.copy(),
            "selected_features": selected_features,
            "selected_count": len(selected_features),
            "mean_f1": mean_f1,
            "mean_balanced_accuracy": mean_balanced_accuracy,
            "sparsity_bonus": float(sparsity_bonus),
            "fitness": float(fitness),
        }
        self.fitness_cache[key] = record
        return record

    def tournament_select(
        self, population: np.ndarray, fitness_values: np.ndarray
    ) -> np.ndarray:
        # Rastgele bir grup icinden en iyi bireyi ebeveyn olarak sec.
        contenders = self.rng.choice(
            len(population),
            size=self.config.tournament_size,
            replace=False,
        )
        winner_index = int(contenders[np.argmax(fitness_values[contenders])])
        return population[winner_index].copy()

    def crossover(
        self, parent_a: np.ndarray, parent_b: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int | None]:
        # Kosul saglanmazsa ebeveynler aynen yeni nesle gecer.
        if len(parent_a) < 2 or self.rng.random() >= self.config.crossover_rate:
            return parent_a.copy(), parent_b.copy(), None

        # Tek nokta caprazlama: kesim noktasindan sonra genler degisir.
        point = int(self.rng.integers(1, len(parent_a)))
        child_a = np.concatenate([parent_a[:point], parent_b[point:]]).astype(np.int8)
        child_b = np.concatenate([parent_b[:point], parent_a[point:]]).astype(np.int8)
        return child_a, child_b, point

    def mutate(self, chromosome: np.ndarray) -> tuple[np.ndarray, list[int]]:
        # Bit-flip mutasyon: secilen genler 0<->1 olarak ters cevrilir.
        mask = self.rng.random(len(chromosome)) < self.config.mutation_rate
        mutation_positions = np.flatnonzero(mask).tolist()
        mutated = chromosome.copy()
        mutated[mask] = 1 - mutated[mask]
        self._ensure_valid_chromosome(mutated)
        return mutated.astype(np.int8), mutation_positions

    def evolve(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        # Genetik algoritmanin ana dongusu burada calisir.
        population = self.initialize_population()
        history: list[dict[str, Any]] = []
        best_overall: dict[str, Any] | None = None

        for generation in range(self.config.generations):
            # Her nesilde tum bireylerin uygunlugunu hesapla.
            evaluations = [self.evaluate_chromosome(chromosome) for chromosome in population]
            fitness_values = np.array([record["fitness"] for record in evaluations])
            best_index = int(np.argmax(fitness_values))
            best_record = evaluations[best_index]

            if best_overall is None or best_record["fitness"] > best_overall["fitness"]:
                best_overall = {
                    **best_record,
                    "generation": generation,
                    "population_index": best_index,
                }

            history.append(
                {
                    "generation": generation,
                    "population": population.copy(),
                    "evaluations": evaluations,
                    "best_fitness": float(np.max(fitness_values)),
                    "avg_fitness": float(np.mean(fitness_values)),
                    "min_fitness": float(np.min(fitness_values)),
                    "best_chromosome": best_record["chromosome"].copy(),
                    "best_features": best_record["selected_features"],
                }
            )

            if generation == self.config.generations - 1:
                break

            # Elit bireyleri dogrudan sonraki nesle tasiyoruz.
            elite_indices = np.argsort(fitness_values)[-self.config.elite_size :][::-1]
            next_population = [population[index].copy() for index in elite_indices]

            while len(next_population) < self.config.population_size:
                # Yeni cocuklar secilim + caprazlama + mutasyon ile uretilir.
                parent_a = self.tournament_select(population, fitness_values)
                parent_b = self.tournament_select(population, fitness_values)
                child_a, child_b, crossover_point = self.crossover(parent_a, parent_b)
                child_a_before_mutation = child_a.copy()
                child_a, mutation_positions_a = self.mutate(child_a)
                child_b, mutation_positions_b = self.mutate(child_b)

                # Sunum gorseli icin ilk anlamli genetik islemi sakliyoruz.
                if (
                    self.demo_operation is None
                    and crossover_point is not None
                ):
                    self.demo_operation = {
                        "parent_a": parent_a.copy(),
                        "parent_b": parent_b.copy(),
                        "child_after_crossover": child_a_before_mutation.copy(),
                        "child_after_mutation": child_a.copy(),
                        "crossover_point": crossover_point,
                        "mutation_positions": mutation_positions_a,
                    }

                next_population.append(child_a)
                if len(next_population) < self.config.population_size:
                    next_population.append(child_b)

            population = np.array(next_population, dtype=np.int8)

        if best_overall is None:
            raise RuntimeError("Genetik algoritma bir çözüm üretemedi.")

        self.best_record = best_overall
        return history, best_overall

    def evaluate_on_test_set(self, selected_features: list[str]) -> dict[str, Any]:
        # En iyi ozellik alt kumesini bu kez ayrilan test setinde olcuyoruz.
        pipeline = self.build_pipeline(selected_features)
        pipeline.fit(self.X_train[selected_features], self.y_train)
        predictions = pipeline.predict(self.X_test[selected_features])

        metrics = {
            "accuracy": float(accuracy_score(self.y_test, predictions)),
            "balanced_accuracy": float(
                balanced_accuracy_score(self.y_test, predictions)
            ),
            "precision": float(precision_score(self.y_test, predictions, zero_division=0)),
            "recall": float(recall_score(self.y_test, predictions, zero_division=0)),
            "f1": float(f1_score(self.y_test, predictions, zero_division=0)),
        }
        return {
            "pipeline": pipeline,
            "predictions": predictions,
            "metrics": metrics,
        }

    def save_population_snapshot(self, snapshot: dict[str, Any], file_name: str) -> None:
        # Bir nesildeki tum bireyleri tablo halinde disari yaziyoruz.
        rows: list[dict[str, Any]] = []
        for individual_id, (chromosome, evaluation) in enumerate(
            zip(snapshot["population"], snapshot["evaluations"])
        ):
            row = {
                "generation": snapshot["generation"],
                "individual_id": individual_id,
                "fitness": evaluation["fitness"],
                "mean_f1": evaluation["mean_f1"],
                "mean_balanced_accuracy": evaluation["mean_balanced_accuracy"],
                "selected_count": evaluation["selected_count"],
                "selected_features": ", ".join(evaluation["selected_features"]),
            }
            for feature_name, gene_value in zip(FEATURE_COLUMNS, chromosome):
                row[feature_name] = int(gene_value)
            rows.append(row)

        pd.DataFrame(rows).to_csv(self.output_dir / file_name, index=False)

    def save_generation_history(self, history: list[dict[str, Any]]) -> None:
        # Nesil bazli ozet tablo: en iyi, ortalama ve en dusuk uygunluk.
        rows = []
        for snapshot in history:
            best_eval = max(snapshot["evaluations"], key=lambda item: item["fitness"])
            rows.append(
                {
                    "generation": snapshot["generation"],
                    "best_fitness": snapshot["best_fitness"],
                    "avg_fitness": snapshot["avg_fitness"],
                    "min_fitness": snapshot["min_fitness"],
                    "best_feature_count": best_eval["selected_count"],
                    "best_features": ", ".join(best_eval["selected_features"]),
                }
            )
        pd.DataFrame(rows).to_csv(self.output_dir / "generation_history.csv", index=False)

    def plot_fitness_progress(self, history: list[dict[str, Any]]) -> None:
        # En iyi ve ortalama uygunlugun nesiller boyunca nasil degistigini cizer.
        generations = [snapshot["generation"] for snapshot in history]
        best_values = [snapshot["best_fitness"] for snapshot in history]
        average_values = [snapshot["avg_fitness"] for snapshot in history]
        minimum_values = [snapshot["min_fitness"] for snapshot in history]

        plt.figure(figsize=(10, 6))
        plt.plot(generations, best_values, marker="o", linewidth=2, label="En iyi uygunluk")
        plt.plot(
            generations,
            average_values,
            marker="s",
            linewidth=2,
            label="Ortalama uygunluk",
        )
        plt.plot(
            generations,
            minimum_values,
            linestyle="--",
            linewidth=1.5,
            label="En dusuk uygunluk",
        )
        plt.title("Nesillere Gore Uygunluk Degisimi")
        plt.xlabel("Nesil")
        plt.ylabel("Uygunluk skoru")
        plt.grid(alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.output_dir / "fitness_progress.png", dpi=220)
        plt.close()

    def plot_population_convergence(
        self, history: list[dict[str, Any]], best_chromosome: np.ndarray
    ) -> None:
        # Ilk ve son nesli karsilastirip populasyonun en iyi bireye yaklasimini gosteri.
        first_snapshot = history[0]
        last_snapshot = history[-1]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
        for axis, snapshot, title in [
            (axes[0], first_snapshot, "Ilk nesil"),
            (axes[1], last_snapshot, "Son nesil"),
        ]:
            chromosome_distances = [
                int(np.sum(np.abs(chromosome - best_chromosome)))
                for chromosome in snapshot["population"]
            ]
            fitness_values = [
                evaluation["fitness"] for evaluation in snapshot["evaluations"]
            ]
            axis.scatter(
                chromosome_distances,
                fitness_values,
                s=65,
                alpha=0.85,
                c="#0f766e",
            )
            axis.axhline(
                y=max(fitness_values),
                color="#b91c1c",
                linestyle="--",
                linewidth=1.5,
                label="Neslin en iyi bireyi",
            )
            axis.set_title(title)
            axis.set_xlabel("En iyi kromozoma Hamming uzakligi")
            axis.set_ylabel("Uygunluk skoru")
            axis.grid(alpha=0.25)
            axis.legend()

        plt.suptitle("Populasyon en iyi bireye yaklasiyor mu?")
        plt.tight_layout()
        plt.savefig(self.output_dir / "population_convergence.png", dpi=220)
        plt.close()

    def plot_chromosome_structure(self, chromosome: np.ndarray) -> None:
        # Kromozomun her genini kutucuk olarak gorsellestiriyoruz.
        fig, ax = plt.subplots(figsize=(16, 4))
        ax.set_xlim(0, len(FEATURE_COLUMNS))
        ax.set_ylim(0, 2.2)
        ax.axis("off")

        for index, (feature_name, gene_value) in enumerate(
            zip(FEATURE_COLUMNS, chromosome)
        ):
            color = "#166534" if int(gene_value) == 1 else "#d1d5db"
            text_color = "white" if int(gene_value) == 1 else "black"
            ax.add_patch(Rectangle((index, 1.1), 0.95, 0.75, color=color))
            ax.text(
                index + 0.475,
                1.48,
                f"G{index + 1}\n{int(gene_value)}",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color=text_color,
            )
            ax.text(
                index + 0.475,
                0.5,
                feature_name.replace("_", "\n"),
                ha="center",
                va="center",
                fontsize=9,
            )

        ax.set_title("Kromozom Yapisi: Her gen bir ozelligi temsil eder")
        fig.text(
            0.02,
            0.02,
            "Kullanilan gen gosterimi: ikili (binary) kodlama | 1=ozellik secili, 0=ozellik disarida",
            fontsize=10,
        )
        plt.tight_layout()
        plt.savefig(self.output_dir / "chromosome_structure.png", dpi=220)
        plt.close()

    def plot_genetic_operations_demo(self) -> None:
        if self.demo_operation is None:
            return

        # Sunumda kullanmak icin ebeveyn, cocuk ve mutasyon adimini ayri goster.
        parent_a = self.demo_operation["parent_a"]
        parent_b = self.demo_operation["parent_b"]
        child_cross = self.demo_operation["child_after_crossover"]
        child_mut = self.demo_operation["child_after_mutation"]
        crossover_point = self.demo_operation["crossover_point"]
        mutation_positions = set(self.demo_operation["mutation_positions"])

        fig, axes = plt.subplots(2, 1, figsize=(16, 5))
        axes[0].axis("off")
        axes[1].axis("off")

        def draw_binary_row(
            axis: plt.Axes,
            values: np.ndarray,
            y: float,
            label: str,
            highlight_after: int | None = None,
            mutated_positions: set[int] | None = None,
        ) -> None:
            # Tek bir binary satiri ekrana ciz.
            axis.text(0.3, y + 0.35, label, fontsize=11, fontweight="bold")
            for index, value in enumerate(values):
                if mutated_positions and index in mutated_positions:
                    color = "#b91c1c"
                elif highlight_after is not None and index >= highlight_after:
                    color = "#0f766e"
                else:
                    color = "#1d4ed8"
                axis.add_patch(Rectangle((1.8 + index, y), 0.9, 0.7, color=color, alpha=0.85))
                axis.text(
                    1.8 + index + 0.45,
                    y + 0.35,
                    str(int(value)),
                    color="white",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                )
            axis.set_xlim(0, 13.5)
            axis.set_ylim(0, 3)

        draw_binary_row(axes[0], parent_a, 1.8, "Ebeveyn A")
        draw_binary_row(axes[0], parent_b, 0.8, "Ebeveyn B")
        axes[0].axvline(1.8 + crossover_point, color="black", linestyle="--", linewidth=1.5)
        axes[0].text(
            1.8 + crossover_point + 0.1,
            2.6,
            f"Crossover noktasi = {crossover_point}",
            fontsize=10,
        )
        axes[0].set_title("Tek nokta caprazlama ornegi")

        draw_binary_row(axes[1], child_cross, 1.8, "Caprazlama sonrasi cocuk", highlight_after=crossover_point)
        draw_binary_row(
            axes[1],
            child_mut,
            0.8,
            "Mutasyon sonrasi cocuk",
            mutated_positions=mutation_positions,
        )
        mutation_text = (
            ", ".join(f"G{index + 1}" for index in sorted(mutation_positions))
            if mutation_positions
            else "Bit flip olmadi"
        )
        axes[1].text(0.3, 0.1, f"Mutasyona ugrayan genler: {mutation_text}", fontsize=10)
        axes[1].set_title("Bit-flip mutasyon ornegi")

        plt.tight_layout()
        plt.savefig(self.output_dir / "genetic_operations_demo.png", dpi=220)
        plt.close()

    def ensure_demo_operation(self) -> None:
        # Otomatik ornek zayifsa, sunum icin daha net bir ornek uret.
        if self.demo_operation is not None:
            parent_a = self.demo_operation["parent_a"]
            parent_b = self.demo_operation["parent_b"]
            mutation_positions = self.demo_operation["mutation_positions"]
            if not np.array_equal(parent_a, parent_b) and mutation_positions:
                return

        parent_a = np.array([1, 0, 1, 1, 0, 1, 0, 1, 0, 0], dtype=np.int8)
        parent_b = np.array([0, 1, 0, 1, 1, 0, 1, 0, 1, 1], dtype=np.int8)
        crossover_point = 5
        child_after_crossover = np.concatenate(
            [parent_a[:crossover_point], parent_b[crossover_point:]]
        ).astype(np.int8)
        child_after_mutation = child_after_crossover.copy()
        mutation_positions = [1, 8]
        for position in mutation_positions:
            child_after_mutation[position] = 1 - child_after_mutation[position]

        self.demo_operation = {
            "parent_a": parent_a,
            "parent_b": parent_b,
            "child_after_crossover": child_after_crossover,
            "child_after_mutation": child_after_mutation,
            "crossover_point": crossover_point,
            "mutation_positions": mutation_positions,
        }

    def plot_model_comparison(
        self, baseline_metrics: dict[str, float], ga_metrics: dict[str, float]
    ) -> None:
        # Tum ozellikler ile GA secili ozellikleri ayni grafikte karsilastir.
        metric_names = ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]
        x_positions = np.arange(len(metric_names))
        width = 0.35

        plt.figure(figsize=(10, 5))
        plt.bar(
            x_positions - width / 2,
            [baseline_metrics[name] for name in metric_names],
            width=width,
            label="Tum ozellikler",
            color="#94a3b8",
        )
        plt.bar(
            x_positions + width / 2,
            [ga_metrics[name] for name in metric_names],
            width=width,
            label="GA secili ozellikler",
            color="#0f766e",
        )
        plt.xticks(x_positions, metric_names)
        plt.ylim(0, 1.0)
        plt.ylabel("Skor")
        plt.title("Temel model ve GA secili model karsilastirmasi")
        plt.legend()
        plt.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(self.output_dir / "baseline_vs_ga.png", dpi=220)
        plt.close()

    def plot_confusion_matrix(self, pipeline: Pipeline, predictions: np.ndarray) -> None:
        # Son modelin hangi siniflarda karistigini gosteren tablo.
        fig, ax = plt.subplots(figsize=(5, 5))
        ConfusionMatrixDisplay.from_predictions(
            self.y_test,
            predictions,
            ax=ax,
            cmap="Blues",
            colorbar=False,
        )
        ax.set_title("GA secili model icin karmasiklik matrisi")
        plt.tight_layout()
        plt.savefig(self.output_dir / "confusion_matrix.png", dpi=220)
        plt.close()

    def save_results(
        self,
        history: list[dict[str, Any]],
        best_overall: dict[str, Any],
        baseline_result: dict[str, Any],
        ga_result: dict[str, Any],
    ) -> None:
        # Tum tablo ve grafik ciktilarini tek noktadan uret.
        self.save_population_snapshot(history[0], "first_generation_population.csv")
        self.save_population_snapshot(history[-1], "last_generation_population.csv")
        self.save_generation_history(history)
        self.plot_fitness_progress(history)
        self.plot_population_convergence(history, best_overall["chromosome"])
        self.plot_chromosome_structure(best_overall["chromosome"])
        self.ensure_demo_operation()
        self.plot_genetic_operations_demo()
        self.plot_model_comparison(
            baseline_result["metrics"],
            ga_result["metrics"],
        )
        self.plot_confusion_matrix(ga_result["pipeline"], ga_result["predictions"])

        # Sonuclari ayrica JSON olarak kaydediyoruz.
        summary = {
            "dataset_path": str(DATA_PATH),
            "sample_count": int(len(self.df)),
            "positive_class_ratio": float(self.df[TARGET_COLUMN].mean()),
            "ga_config": {
                "population_size": self.config.population_size,
                "generations": self.config.generations,
                "crossover_rate": self.config.crossover_rate,
                "mutation_rate": self.config.mutation_rate,
                "elite_size": self.config.elite_size,
                "tournament_size": self.config.tournament_size,
                "cv_folds": self.config.cv_folds,
                "test_size": self.config.test_size,
                "seed": self.config.seed,
            },
            "best_generation": int(best_overall["generation"]),
            "best_fitness": float(best_overall["fitness"]),
            "best_chromosome": [int(value) for value in best_overall["chromosome"]],
            "selected_features": best_overall["selected_features"],
            "selected_feature_count": int(best_overall["selected_count"]),
            "cross_validation_scores": {
                "mean_f1": float(best_overall["mean_f1"]),
                "mean_balanced_accuracy": float(
                    best_overall["mean_balanced_accuracy"]
                ),
                "sparsity_bonus": float(best_overall["sparsity_bonus"]),
            },
            "baseline_test_metrics": baseline_result["metrics"],
            "ga_test_metrics": ga_result["metrics"],
        }
        with open(self.output_dir / "results_summary.json", "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    # Komut satirindan GA parametrelerini degistirebilmek icin.
    parser = argparse.ArgumentParser(
        description="Toprak kalitesi / uyumluluk siniflandirmasinda GA ile ozellik secimi"
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DATA_PATH,
        help="CSV veri seti yolu",
    )
    parser.add_argument(
        "--population-size",
        type=int,
        default=24,
        help="Populasyondaki birey sayisi",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=20,
        help="Toplam nesil sayisi",
    )
    parser.add_argument(
        "--mutation-rate",
        type=float,
        default=0.10,
        help="Gen basina mutasyon olasiligi",
    )
    parser.add_argument(
        "--crossover-rate",
        type=float,
        default=0.85,
        help="Caprazlama olasiligi",
    )
    return parser.parse_args()


def main() -> None:
    # Program akisi: veriyi oku, GA'yi calistir, modeli olc, ciktilari kaydet.
    args = parse_args()
    df = pd.read_csv(args.data_path)

    config = GAConfig(
        population_size=args.population_size,
        generations=args.generations,
        mutation_rate=args.mutation_rate,
        crossover_rate=args.crossover_rate,
    )
    ga = SoilQualityGA(df, config)
    history, best_overall = ga.evolve()

    baseline_result = ga.evaluate_on_test_set(FEATURE_COLUMNS)
    ga_result = ga.evaluate_on_test_set(best_overall["selected_features"])
    ga.save_results(history, best_overall, baseline_result, ga_result)

    print("En iyi kromozom:", [int(value) for value in best_overall["chromosome"]])
    print("Secilen ozellikler:", ", ".join(best_overall["selected_features"]))
    print("En iyi uygunluk:", round(best_overall["fitness"], 4))
    print("GA test F1:", round(ga_result["metrics"]["f1"], 4))
    print("Ciktilar:", ga.output_dir)


if __name__ == "__main__":
    main()
