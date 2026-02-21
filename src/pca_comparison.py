"""
Classical vs. quantum PCA comparison.

This script synthesizes configurable toy datasets, runs a numpy-based linear PCA baseline,
a classical RBF kernel PCA, and a quantum kernel PCA that evaluates a ZZ feature map via
state overlaps.  It helps illustrate when non-linear (classical or quantum) feature maps
pick up structure that linear PCA misses, and provides quick side-by-side plots.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector


@dataclass
class Standardizer:
    mean_: np.ndarray
    scale_: np.ndarray

    @classmethod
    def fit(cls, data: np.ndarray) -> "Standardizer":
        mean = data.mean(axis=0)
        scale = data.std(axis=0, ddof=0)
        scale[scale == 0.0] = 1.0
        return cls(mean, scale)

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.mean_) / self.scale_


@dataclass
class PCAResult:
    components: np.ndarray
    explained_variance_ratio: np.ndarray


def build_dataset(
    seed: int,
    total_samples: int,
    dataset: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create toy datasets with controllable non-linear structure."""
    rng = np.random.default_rng(seed)

    if dataset == "gaussians":
        per_class = max(2, total_samples // 2)
        cov_a = np.array(
            [
                [0.35, 0.20, 0.10],
                [0.20, 0.40, -0.05],
                [0.10, -0.05, 0.30],
            ]
        )
        cov_b = np.array(
            [
                [0.25, -0.15, 0.05],
                [-0.15, 0.30, 0.12],
                [0.05, 0.12, 0.45],
            ]
        )
        cluster_a = rng.multivariate_normal(mean=[0.5, 0.2, -0.2], cov=cov_a, size=per_class)
        cluster_b = rng.multivariate_normal(mean=[-0.6, -0.3, 0.8], cov=cov_b, size=per_class)
        data = np.vstack([cluster_a, cluster_b])
        labels = np.concatenate(
            [np.zeros(len(cluster_a), dtype=int), np.ones(len(cluster_b), dtype=int)]
        )
        return data, labels

    if dataset == "circles":
        per_class = max(2, total_samples // 2)
        angles_inner = rng.uniform(0, 2 * np.pi, size=per_class)
        angles_outer = rng.uniform(0, 2 * np.pi, size=per_class)
        noise_inner = rng.normal(0, 0.05, size=(per_class, 2))
        noise_outer = rng.normal(0, 0.05, size=(per_class, 2))

        inner = np.column_stack(
            [0.6 * np.cos(angles_inner), 0.6 * np.sin(angles_inner)]
        ) + noise_inner
        outer = np.column_stack(
            [1.4 * np.cos(angles_outer), 1.4 * np.sin(angles_outer)]
        ) + noise_outer

        inner = np.column_stack([inner, np.full(per_class, -0.4)])
        outer = np.column_stack([outer, np.full(per_class, 0.4)])

        data = np.vstack([inner, outer])
        labels = np.concatenate(
            [np.zeros(len(inner), dtype=int), np.ones(len(outer), dtype=int)]
        )
        return data, labels

    if dataset == "xor":
        per_pattern = max(2, total_samples // 4)
        corners = np.array(
            [
                [1.0, 1.0, 1.0],
                [1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [-1.0, -1.0, 1.0],
            ]
        )
        labels = np.array([0, 1, 1, 0])
        idx = np.repeat(np.arange(4), per_pattern)
        rng.shuffle(idx)
        sampled_points = corners[idx]
        noisy = sampled_points + rng.normal(0, 0.25, size=sampled_points.shape)
        return noisy, labels[idx]

    raise ValueError(f"Unsupported dataset '{dataset}'")


def run_classical_pca(data: np.ndarray, n_components: int) -> Tuple[PCAResult, Standardizer]:
    scaler = Standardizer.fit(data)
    scaled = scaler.transform(data)

    cov = np.cov(scaled, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
    total_var = np.sum(eigvals)
    if total_var <= 0:
        raise RuntimeError("Covariance matrix variance collapsed to zero.")

    comps = eigvecs[:, :n_components]
    transformed = scaled @ comps
    explained = eigvals[:n_components] / total_var

    return PCAResult(transformed, explained), scaler


def _center_kernel(kernel: np.ndarray) -> np.ndarray:
    n = kernel.shape[0]
    ones = np.ones((n, n)) / n
    return kernel - ones @ kernel - kernel @ ones + ones @ kernel @ ones


def run_kernel_pca_from_matrix(kernel: np.ndarray, n_components: int) -> PCAResult:
    centered = _center_kernel(kernel)
    eigvals, eigvecs = np.linalg.eigh(centered)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    eigvals = np.clip(eigvals, a_min=0.0, a_max=None)
    total = np.sum(eigvals)
    if total <= 0:
        raise RuntimeError("Kernel matrix variance collapsed to zero.")

    top_vals = eigvals[:n_components]
    top_vecs = eigvecs[:, :n_components]
    transformed = top_vecs * np.sqrt(np.maximum(top_vals, 1e-12))
    explained = top_vals / total
    return PCAResult(transformed, explained)


def evaluate_quantum_kernel(feature_map: ZZFeatureMap, data: np.ndarray) -> np.ndarray:
    """Compute fidelity kernel matrix using statevector simulation."""

    def state_for(sample: np.ndarray) -> Statevector:
        assignment = dict(zip(feature_map.parameters, sample))
        bound = feature_map.assign_parameters(assignment)
        return Statevector.from_instruction(bound)

    states = [state_for(row) for row in data]
    size = len(states)
    kernel = np.zeros((size, size), dtype=float)
    for i in range(size):
        kernel[i, i] = 1.0
        for j in range(i + 1, size):
            fidelity = abs(states[i].inner(states[j])) ** 2
            kernel[i, j] = kernel[j, i] = fidelity
    return kernel


def run_quantum_kernel_pca(
    data: np.ndarray,
    n_components: int,
    reps: int,
    entanglement: str,
) -> Tuple[PCAResult, Standardizer]:
    scaler = Standardizer.fit(data)
    scaled = scaler.transform(data)

    feature_map = ZZFeatureMap(
        feature_dimension=scaled.shape[1],
        reps=reps,
        entanglement=entanglement,
    )
    kernel_matrix = evaluate_quantum_kernel(feature_map, scaled)
    kpca = run_kernel_pca_from_matrix(kernel_matrix, n_components)
    return kpca, scaler


def rbf_kernel(data: np.ndarray, gamma: float) -> np.ndarray:
    diff = data[:, None, :] - data[None, :, :]
    sq_dist = np.sum(diff**2, axis=-1)
    return np.exp(-gamma * sq_dist)


def run_rbf_kernel_pca(
    data: np.ndarray,
    n_components: int,
    gamma: float,
) -> Tuple[PCAResult, Standardizer]:
    scaler = Standardizer.fit(data)
    scaled = scaler.transform(data)
    kernel = rbf_kernel(scaled, gamma=gamma)
    kpca = run_kernel_pca_from_matrix(kernel, n_components)
    return kpca, scaler


def compare_components(*results: PCAResult) -> Dict[Tuple[int, int], np.ndarray]:
    """Pairwise correlations between embeddings."""
    correlations: Dict[Tuple[int, int], np.ndarray] = {}
    for i, left in enumerate(results):
        for j in range(i + 1, len(results)):
            right = results[j]
            min_len = min(left.components.shape[1], right.components.shape[1])
            corr = []
            for idx in range(min_len):
                corr.append(
                    np.corrcoef(left.components[:, idx], right.components[:, idx])[0, 1]
                )
            correlations[(i, j)] = np.asarray(corr)
    return correlations


def plot_embeddings(
    embeddings: Dict[str, PCAResult],
    labels: np.ndarray | None,
    save_path: str | None,
) -> None:
    if not embeddings:
        return

    num_views = len(embeddings)
    fig, axes = plt.subplots(1, num_views, figsize=(5 * num_views, 4), squeeze=False)
    axes = axes.ravel()

    if labels is not None:
        unique = np.unique(labels)
        palette = plt.colormaps.get_cmap("tab10")
        color_lookup = {lab: palette(i % palette.N) for i, lab in enumerate(unique)}
        colors = [color_lookup[int(lab)] for lab in labels]
    else:
        colors = "tab:blue"

    for ax, (name, result) in zip(axes, embeddings.items()):
        if result.components.shape[1] == 0:
            continue
        xs = result.components[:, 0]
        ys = result.components[:, 1] if result.components.shape[1] > 1 else np.zeros_like(xs)
        ax.scatter(xs, ys, c=colors, alpha=0.75, edgecolor="none")
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.set_title(name)

    fig.suptitle("Embedding comparison", fontsize=12)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    else:
        plt.show()

    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--components",
        type=int,
        default=2,
        help="Number of principal components to compute.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for synthetic data generation.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=120,
        help="Total number of synthetic samples to generate.",
    )
    parser.add_argument(
        "--dataset",
        choices=("xor", "circles", "gaussians"),
        default="xor",
        help="Toy dataset to analyse; 'xor' and 'circles' emphasise non-linear structure.",
    )
    parser.add_argument(
        "--rbf-gamma",
        type=float,
        default=1.5,
        help="Gamma hyperparameter for the classical RBF kernel PCA.",
    )
    parser.add_argument(
        "--feature-map-reps",
        type=int,
        default=2,
        help="Number of repetitions for the ZZ feature map in the quantum kernel.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Disable the interactive embedding plots.",
    )
    parser.add_argument(
        "--save-plot",
        type=str,
        default=None,
        help="Optional path to save the embedding figure (still generates it).",
    )
    args = parser.parse_args()

    data, labels = build_dataset(
        seed=args.seed,
        total_samples=args.samples,
        dataset=args.dataset,
    )

    linear, linear_scaler = run_classical_pca(data, n_components=args.components)
    rbf, _ = run_rbf_kernel_pca(data, n_components=args.components, gamma=args.rbf_gamma)
    quantum, quantum_scaler = run_quantum_kernel_pca(
        data,
        n_components=args.components,
        reps=args.feature_map_reps,
        entanglement="linear",
    )

    pairwise_corr = compare_components(linear, rbf, quantum)

    header = f"PCA comparison ({data.shape[0]} samples, {data.shape[1]} features, dataset='{args.dataset}')"
    print(header)
    print("-" * len(header))
    print("Linear PCA explained variance ratio :", np.round(linear.explained_variance_ratio, 4))
    print("RBF kernel PCA explained variance  :", np.round(rbf.explained_variance_ratio, 4))
    print("Quantum kernel PCA explained variance:", np.round(quantum.explained_variance_ratio, 4))

    for (i, j), corr in pairwise_corr.items():
        names = ["Linear", "RBF", "Quantum"]
        print(f"{names[i]} vs {names[j]} component corr        :", np.round(corr, 4))

    print()
    print("Scaling comparisons (mean -> std) for first feature:")
    print("  Linear scaler : {:.3f} -> {:.3f}".format(linear_scaler.mean_[0], linear_scaler.scale_[0]))
    print("  Quantum scaler: {:.3f} -> {:.3f}".format(quantum_scaler.mean_[0], quantum_scaler.scale_[0]))
    print()

    should_plot = not args.no_plot or args.save_plot
    if should_plot:
        plot_embeddings(
            {
                "Linear PCA": linear,
                "RBF kernel PCA": rbf,
                "Quantum kernel PCA": quantum,
            },
            labels=labels,
            save_path=args.save_plot,
        )


if __name__ == "__main__":
    main()
