from __future__ import annotations

import os
import random
import statistics
from collections import deque
from dataclasses import dataclass
from time import perf_counter
from typing import Dict, List, Optional, Set, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# 1. Базовая объектная модель графа
# ============================================================

NodeName = Union[str, Tuple[int, int]]


@dataclass(frozen=True)
class Node:
    """Узел графа. Для городов — строка, для сетки — пара (x, y)."""

    name: NodeName

    def __str__(self) -> str:
        return str(self.name)


@dataclass(frozen=True)
class Edge:
    """Ориентированное ребро графа."""

    source: Node
    destination: Node


class Digraph:
    """Ориентированный граф на основе словаря смежности."""

    def __init__(self) -> None:
        self._edges: Dict[Node, List[Node]] = {}

    def add_node(self, node: Node) -> None:
        """Добавить узел в граф."""
        self._edges.setdefault(node, [])

    def add_edge(self, edge: Edge) -> None:
        """Добавить ориентированное ребро."""
        self.add_node(edge.source)
        self.add_node(edge.destination)
        if edge.destination not in self._edges[edge.source]:
            self._edges[edge.source].append(edge.destination)

    def children_of(self, node: Node) -> List[Node]:
        """Вернуть список смежных узлов."""
        return self._edges.get(node, [])

    def nodes(self) -> List[Node]:
        """Вернуть все узлы графа."""
        return list(self._edges.keys())

    def __len__(self) -> int:
        return len(self._edges)


class Graph(Digraph):
    """Неориентированный граф. Ребро добавляется в обе стороны."""

    def add_edge(self, edge: Edge) -> None:
        self.add_node(edge.source)
        self.add_node(edge.destination)

        if edge.destination not in self._edges[edge.source]:
            self._edges[edge.source].append(edge.destination)
        if edge.source not in self._edges[edge.destination]:
            self._edges[edge.destination].append(edge.source)


# ============================================================
# 2. Генератор сетки с препятствиями
# ============================================================

class GridGraphBuilder:
    """
    Генерирует 2D-сетку N x M с препятствиями.

    Узлы — свободные клетки (x, y). Рёбра соединяют 4-соседей:
    (x+1, y), (x-1, y), (x, y+1), (x, y-1).
    """

    def __init__(
        self,
        width: int,
        height: int,
        obstacle_density: float = 0.0,
        seed: Optional[int] = None,
        deterministic: bool = False,
    ) -> None:
        if not (0.0 <= obstacle_density <= 1.0):
            raise ValueError("obstacle_density должен быть в диапазоне [0, 1]")

        self.width = width
        self.height = height
        self.obstacle_density = obstacle_density
        self.seed = seed
        self.deterministic = deterministic
        self.obstacles: Set[Tuple[int, int]] = set()

    def _is_obstacle(self, x: int, y: int, rng: random.Random) -> bool:
        """Определить, является ли клетка препятствием."""
        if self.deterministic:
            # Детерминированный псевдослучайный шаблон
            h = (x * 73856093) ^ (y * 19349663) ^ ((self.seed or 0) * 83492791)
            return (h % 1000) / 1000.0 < self.obstacle_density

        return rng.random() < self.obstacle_density

    def build(
        self,
        start: Optional[Tuple[int, int]] = None,
        end: Optional[Tuple[int, int]] = None,
    ) -> Graph:
        """
        Построить граф сетки.

        :param start: стартовая клетка, принудительно делается свободной
        :param end: финишная клетка, принудительно делается свободной
        :return: неориентированный Graph
        """
        self.obstacles = set()
        rng = random.Random(self.seed) if self.seed is not None else random.Random()

        for y in range(self.height):
            for x in range(self.width):
                if (x, y) == start or (x, y) == end:
                    continue
                if self._is_obstacle(x, y, rng):
                    self.obstacles.add((x, y))

        # Старт и финиш всегда свободны
        if start is not None:
            self.obstacles.discard(start)
        if end is not None:
            self.obstacles.discard(end)

        graph = Graph()

        # Добавляем свободные узлы
        for y in range(self.height):
            for x in range(self.width):
                if (x, y) not in self.obstacles:
                    graph.add_node(Node((x, y)))

        # Добавляем рёбра к правому и нижнему соседу
        for y in range(self.height):
            for x in range(self.width):
                if (x, y) in self.obstacles:
                    continue

                src = Node((x, y))
                for dx, dy in ((1, 0), (0, 1)):
                    nx, ny = x + dx, y + dy
                    if (
                        0 <= nx < self.width
                        and 0 <= ny < self.height
                        and (nx, ny) not in self.obstacles
                    ):
                        graph.add_edge(Edge(src, Node((nx, ny))))

        return graph


# ============================================================
# 3. Вспомогательные функции
# ============================================================

def _ordered_neighbors(
    graph: Digraph,
    node: Node,
    order: Optional[List[Tuple[int, int]]] = None,
) -> List[Node]:
    """
    Вернуть соседей в заданном порядке направлений.

    order — список смещений (dx, dy), например:
    [(1, 0), (0, 1), (-1, 0), (0, -1)] — вправо, вниз, влево, вверх.
    """
    neighbors = graph.children_of(node)

    if order is None or not isinstance(node.name, tuple):
        return neighbors

    def key_func(child: Node) -> int:
        if not isinstance(child.name, tuple):
            return len(order)
        dx = child.name[0] - node.name[0]
        dy = child.name[1] - node.name[1]
        try:
            return order.index((dx, dy))
        except ValueError:
            return len(order)

    return sorted(neighbors, key=key_func)


def _mean(values: List[float]) -> float:
    """Безопасное среднее."""
    return statistics.mean(values) if values else float("nan")


# ============================================================
# 4. Алгоритмы поиска: DFS и BFS
# ============================================================

def dfs_explored(
    graph: Digraph,
    start: Node,
    end: Node,
    path: Optional[List[Node]] = None,
    shortest: Optional[List[Node]] = None,
    order: Optional[List[Tuple[int, int]]] = None,
    max_expanded: Optional[int] = None,
) -> Tuple[Optional[List[Node]], int, Set[Node], int]:
    """
    Рекурсивный DFS с отсечением неоптимальных путей.

    Возвращает:
        best_path — лучший найденный путь или None;
        expanded — число раскрытых вершин;
        explored — множество раскрытых вершин;
        max_depth — максимальная глубина рекурсии.
    """
    if path is None:
        path = []

    best: Optional[List[Node]] = shortest
    expanded = 0
    explored: Set[Node] = set()
    max_depth = 0  # Счетчик глубины рекурсии

    def visit(current: Node, current_path: List[Node], depth: int) -> None:
        nonlocal best, expanded, max_depth
        
        if depth > max_depth:
            max_depth = depth

        if max_expanded is not None and expanded >= max_expanded:
            return

        expanded += 1
        explored.add(current)
        current_path = current_path + [current]

        if current == end:
            if best is None or len(current_path) < len(best):
                best = current_path
            return

        # Отсечение: путь уже не короче лучшего
        if best is not None and len(current_path) >= len(best):
            return

        for nxt in _ordered_neighbors(graph, current, order):
            if nxt not in current_path:
                visit(nxt, current_path, depth + 1)
                if max_expanded is not None and expanded >= max_expanded:
                    return

    visit(start, path, 0)
    return best, expanded, explored, max_depth


def dfs(
    graph: Digraph,
    start: Node,
    end: Node,
    path: Optional[List[Node]] = None,
    shortest: Optional[List[Node]] = None,
    order: Optional[List[Tuple[int, int]]] = None,
    max_expanded: Optional[int] = None,
) -> Tuple[Optional[List[Node]], int, int]:
    """Обёртка DFS: возвращает (лучший путь, число раскрытых вершин, макс. глубина)."""
    best, expanded, _, max_depth = dfs_explored(
        graph=graph,
        start=start,
        end=end,
        path=path,
        shortest=shortest,
        order=order,
        max_expanded=max_expanded,
    )
    return best, expanded, max_depth


def bfs_explored(
    graph: Digraph,
    start: Node,
    end: Node,
) -> Tuple[Optional[List[Node]], int, Set[Node]]:
    """
    BFS на очереди. Гарантирует минимальное число рёбер в невзвешенном графе.

    Возвращает:
        path — кратчайший путь или None;
        expanded — число раскрытых вершин;
        explored — множество раскрытых вершин.
    """
    if start == end:
        return [start], 1, {start}

    frontier: deque[List[Node]] = deque([[start]])
    visited: Set[Node] = {start}
    expanded = 0
    explored: Set[Node] = set()

    while frontier:
        current_path = frontier.popleft()
        expanded += 1
        current = current_path[-1]
        explored.add(current)

        if current == end:
            return current_path, expanded, explored

        for nxt in graph.children_of(current):
            if nxt not in visited:
                visited.add(nxt)
                frontier.append(current_path + [nxt])

    return None, expanded, explored


def bfs(graph: Digraph, start: Node, end: Node) -> Tuple[Optional[List[Node]], int]:
    """Обёртка BFS: возвращает (кратчайший путь, число раскрытых вершин)."""
    path, expanded, _ = bfs_explored(graph, start, end)
    return path, expanded


# ============================================================
# 5. Модельный граф городов из лекции
# ============================================================

def build_city_graph() -> Tuple[Digraph, Dict[str, Node]]:
    """Построить ориентированный граф городов."""
    names = ["Boston", "New York", "Chicago", "Denver", "Phoenix", "Los Angeles"]
    nodes = {name: Node(name) for name in names}

    graph = Digraph()
    for node in nodes.values():
        graph.add_node(node)

    city_edges = [
        ("Boston", "New York"),
        ("Boston", "Chicago"),
        ("New York", "Denver"),
        ("Chicago", "Denver"),
        ("Denver", "Phoenix"),
        ("Denver", "Los Angeles"),
        ("Phoenix", "Los Angeles"),
    ]

    for src, dst in city_edges:
        graph.add_edge(Edge(nodes[src], nodes[dst]))

    return graph, nodes


def run_city_validation() -> None:
    """Проверка DFS/BFS на модельном графе лекции."""
    graph, nodes = build_city_graph()

    print("=" * 70)
    print("Проверка на графе городов")
    print("=" * 70)

    for src_name, dst_name in [("Boston", "Chicago"), ("Chicago", "Boston")]:
        start = nodes[src_name]
        end = nodes[dst_name]

        dfs_path, dfs_expanded, _ = dfs(graph, start, end)
        bfs_path, bfs_expanded = bfs(graph, start, end)

        print(f"\n{src_name} -> {dst_name}")
        print(f"  DFS: путь = {[str(n) for n in dfs_path] if dfs_path else None}, "
              f"раскрыто = {dfs_expanded}")
        print(f"  BFS: путь = {[str(n) for n in bfs_path] if bfs_path else None}, "
              f"раскрыто = {bfs_expanded}")


# ============================================================
# 6. Численные эксперименты на сетках
# ============================================================

def run_grid_experiment(
    size: int = 20,
    density: float = 0.2,
    num_runs: int = 50,
) -> None:
    """Серия из num_runs запусков на случайных лабиринтах size x size."""
    print("\n" + "=" * 70)
    print(f"Серия экспериментов: сетка {size}x{size}, p={density}, запусков={num_runs}")
    print("=" * 70)

    dfs_lengths: List[int] = []
    bfs_lengths: List[int] = []
    dfs_expanded: List[int] = []
    bfs_expanded: List[int] = []
    dfs_times: List[float] = []
    bfs_times: List[float] = []
    dfs_success = 0
    bfs_success = 0

    start_xy = (0, 0)
    end_xy = (size - 1, size - 1)

    for seed in range(num_runs):
        builder = GridGraphBuilder(width=size, height=size, obstacle_density=density, seed=seed)
        graph = builder.build(start=start_xy, end=end_xy)

        start = Node(start_xy)
        end = Node(end_xy)

        t0 = perf_counter()
        dfs_path, dfs_exp, _, _ = dfs_explored(
            graph, start, end,
            order=[(1, 0), (0, 1), (-1, 0), (0, -1)],
            max_expanded=50_000,
        )
        t1 = perf_counter()

        t2 = perf_counter()
        bfs_path, bfs_exp, _ = bfs_explored(graph, start, end)
        t3 = perf_counter()

        dfs_times.append(t1 - t0)
        bfs_times.append(t3 - t2)
        dfs_expanded.append(dfs_exp)
        bfs_expanded.append(bfs_exp)

        if dfs_path is not None:
            dfs_success += 1
            dfs_lengths.append(len(dfs_path) - 1)
        if bfs_path is not None:
            bfs_success += 1
            bfs_lengths.append(len(bfs_path) - 1)

    print(f"DFS: успешных запусков = {dfs_success}/{num_runs}")
    print(f"     средняя длина пути = {_mean(dfs_lengths):.2f}")
    print(f"     среднее число раскрытых вершин = {_mean(dfs_expanded):.2f}")
    print(f"     среднее время = {_mean(dfs_times) * 1000:.3f} мс")

    print(f"BFS: успешных запусков = {bfs_success}/{num_runs}")
    print(f"     средняя длина пути = {_mean(bfs_lengths):.2f}")
    print(f"     среднее число раскрытых вершин = {_mean(bfs_expanded):.2f}")
    print(f"     среднее время = {_mean(bfs_times) * 1000:.3f} мс")


def run_dfs_order_experiment(
    size: int = 20,
    density: float = 0.2,
    seed: int = 42,
) -> None:
    """Исследование влияния порядка обхода соседей в DFS."""
    print("\n" + "=" * 70)
    print("Влияние порядка обхода соседей в DFS")
    print("=" * 70)

    start_xy = (0, 0)
    end_xy = (size - 1, size - 1)

    builder = GridGraphBuilder(size, size, density, seed=seed)
    graph = builder.build(start=start_xy, end=end_xy)

    start = Node(start_xy)
    end = Node(end_xy)

    orders = {
        "вправо, вниз, влево, вверх": [(1, 0), (0, 1), (-1, 0), (0, -1)],
        "влево, вверх, вправо, вниз": [(-1, 0), (0, -1), (1, 0), (0, 1)],
    }

    for name, order in orders.items():
        path, expanded, _, max_depth = dfs_explored(
            graph, start, end, order=order, max_expanded=50_000
        )
        length = len(path) - 1 if path is not None else None
        print(f"{name}: длина = {length}, раскрыто = {expanded}, макс. глубина = {max_depth}")


def run_trivial_grid_tests() -> None:
    """Тесты на тривиальных сетках для верификации кода."""
    print("\n" + "=" * 70)
    print("Тесты на тривиальных сетках")
    print("=" * 70)

    # --- Тест 1: Прямая линия без препятствий ---
    print("\n1. Прямая линия без препятствий (сетка 5x1)")
    builder_line = GridGraphBuilder(width=5, height=1, obstacle_density=0.0)
    graph_line = builder_line.build(start=(0, 0), end=(4, 0))
    
    start = Node((0, 0))
    end = Node((4, 0))
    
    bfs_path, _ = bfs(graph_line, start, end)
    dfs_path, _, _ = dfs(graph_line, start, end, max_expanded=100)
    
    print(f"  BFS: {[n.name for n in bfs_path] if bfs_path else None}")
    print(f"  DFS: {[n.name for n in dfs_path] if dfs_path else None}")
    print("  Ожидание: путь из 5 узлов по прямой.")

    # --- Тест 2: Граф с циклом ---
    print("\n2. Граф с циклом (сетка 3x3 без стен)")
    builder_cycle = GridGraphBuilder(width=3, height=3, obstacle_density=0.0)
    graph_cycle = builder_cycle.build(start=(0, 0), end=(2, 2))
    
    start = Node((0, 0))
    end = Node((2, 2))
    
    bfs_path, _ = bfs(graph_cycle, start, end)
    dfs_path, _, _ = dfs(graph_cycle, start, end, max_expanded=100)
    
    print(f"  BFS: {[n.name for n in bfs_path] if bfs_path else None}")
    print(f"  DFS: {[n.name for n in dfs_path] if dfs_path else None}")
    print("  Ожидание: алгоритмы завершились, не ушли в бесконечный цикл.")

    # --- Тест 3: Отсутствие пути ---
    print("\n3. Отсутствие пути (цель окружена стенами)")
    builder_no_path = GridGraphBuilder(width=5, height=5, obstacle_density=0.0)
    graph_no_path = builder_no_path.build(start=(0, 0), end=(2, 2))
    
    target = Node((2, 2))
    neighbors = list(graph_no_path.children_of(target))
    for neighbor in neighbors:
        graph_no_path._edges[neighbor].remove(target)
    graph_no_path._edges[target].clear()
    
    start = Node((0, 0))
    end = target
    
    bfs_path, _ = bfs(graph_no_path, start, end)
    dfs_path, _, _ = dfs(graph_no_path, start, end, max_expanded=100)
    
    print(f"  BFS: {[n.name for n in bfs_path] if bfs_path else None}")
    print(f"  DFS: {[n.name for n in dfs_path] if dfs_path else None}")
    print("  Ожидание: None (пути нет).")


def run_comparison_experiment(
    sizes: Tuple[int, ...] = (10, 20, 30),
    densities: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4),
    runs_per_case: int = 10,
) -> Dict[Tuple[int, float], Dict[str, float]]:
    """Сравнить среднее число раскрытых вершин для BFS и DFS."""
    print("\n" + "=" * 70)
    print("Сравнительный эксперимент: размер сетки × плотность препятствий")
    print("=" * 70)

    results: Dict[Tuple[int, float], Dict[str, float]] = {}

    for size in sizes:
        for density in densities:
            bfs_exp_values: List[int] = []
            dfs_exp_values: List[int] = []

            for seed in range(runs_per_case):
                start_xy = (0, 0)
                end_xy = (size - 1, size - 1)

                builder = GridGraphBuilder(size, size, density, seed=seed)
                graph = builder.build(start=start_xy, end=end_xy)
                start = Node(start_xy)
                end = Node(end_xy)

                _, bfs_exp, _ = bfs_explored(graph, start, end)
                _, dfs_exp, _, _ = dfs_explored(
                    graph, start, end,
                    order=[(1, 0), (0, 1), (-1, 0), (0, -1)],
                    max_expanded=50_000,
                )

                bfs_exp_values.append(bfs_exp)
                dfs_exp_values.append(dfs_exp)

            results[(size, density)] = {
                "bfs_avg_expanded": _mean(bfs_exp_values),
                "dfs_avg_expanded": _mean(dfs_exp_values),
            }

            print(
                f"size={size:2d}, p={density:.1f}: "
                f"BFS={results[(size, density)]['bfs_avg_expanded']:.1f}, "
                f"DFS={results[(size, density)]['dfs_avg_expanded']:.1f}"
            )

    # Графики
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for size in sizes:
        xs = list(densities)
        bfs_ys = [results[(size, d)]["bfs_avg_expanded"] for d in densities]
        dfs_ys = [results[(size, d)]["dfs_avg_expanded"] for d in densities]

        axes[0].plot(xs, bfs_ys, marker="o", label=f"BFS {size}x{size}")
        axes[0].plot(xs, dfs_ys, marker="x", linestyle="--", label=f"DFS {size}x{size}")

    axes[0].set_xlabel("Плотность препятствий p")
    axes[0].set_ylabel("Среднее число раскрытых вершин")
    axes[0].set_title("BFS vs DFS: влияние плотности")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7)

    for density in densities:
        xs = list(sizes)
        bfs_ys = [results[(s, density)]["bfs_avg_expanded"] for s in sizes]
        dfs_ys = [results[(s, density)]["dfs_avg_expanded"] for s in sizes]

        axes[1].plot(xs, bfs_ys, marker="o", label=f"BFS p={density}")
        axes[1].plot(xs, dfs_ys, marker="x", linestyle="--", label=f"DFS p={density}")

    axes[1].set_xlabel("Размер сетки N (NxN)")
    axes[1].set_ylabel("Среднее число раскрытых вершин")
    axes[1].set_title("BFS vs DFS: влияние размера")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=6)

    plt.tight_layout()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_path_comparison = os.path.join(script_dir, "comparison_plot.png")
    plt.savefig(save_path_comparison, dpi=300, bbox_inches="tight")
    print(f"\n[Сохранено] График сравнения: {save_path_comparison}")
    
    plt.show()
    return results


# ============================================================
# 7. Визуализация
# ============================================================
def visualize_trivial_tests() -> None:
    """Визуализация трех тривиальных тестов (3 отдельных графика)."""
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # ==========================================
    # --- Тест 1: Прямая линия ---
    # ==========================================
    fig1 = plt.figure(figsize=(6, 3))
    ax1 = fig1.add_subplot(111)
    ax1.set_title("Тест 1: Прямая линия")
    
    builder1 = GridGraphBuilder(5, 1, 0.0)
    graph1 = builder1.build((0, 0), (4, 0))
    path1, _ = bfs(graph1, Node((0, 0)), Node((4, 0)))
    
    ax1.imshow(np.ones((1, 5, 3)), origin="upper")
    xs = [n.name[0] for n in path1]
    ys = [n.name[1] for n in path1]
    ax1.plot(xs, ys, 'r-o', linewidth=2)
    ax1.set_xticks([]); ax1.set_yticks([])
    
    plt.tight_layout()
    save_path1 = os.path.join(script_dir, "trivial_test_1_line.png")
    plt.savefig(save_path1, dpi=300, bbox_inches="tight")
    print(f"[Сохранено] Тест 1 (Прямая): {save_path1}")
    plt.show()

    # ==========================================
    # --- Тест 2: Граф с циклом ---
    # ==========================================
    fig2 = plt.figure(figsize=(5, 5))
    ax2 = fig2.add_subplot(111)
    ax2.set_title("Тест 2: Граф с циклом (3x3)")
    
    builder2 = GridGraphBuilder(3, 3, 0.0)
    graph2 = builder2.build((0, 0), (2, 2))
    path2, _ = bfs(graph2, Node((0, 0)), Node((2, 2)))
    
    ax2.imshow(np.ones((3, 3, 3)), origin="upper")
    xs = [n.name[0] for n in path2]
    ys = [n.name[1] for n in path2]
    ax2.plot(xs, ys, 'r-o', linewidth=2)
    ax2.scatter([0], [0], c='g', s=100, zorder=5)
    ax2.scatter([2], [2], c='b', s=100, zorder=5)
    ax2.set_xticks([]); ax2.set_yticks([])
    
    plt.tight_layout()
    save_path2 = os.path.join(script_dir, "trivial_test_2_cycle.png")
    plt.savefig(save_path2, dpi=300, bbox_inches="tight")
    print(f"[Сохранено] Тест 2 (Цикл): {save_path2}")
    plt.show()

    # ==========================================
    # --- Тест 3: Окружение стеной ---
    # ==========================================
    fig3 = plt.figure(figsize=(5, 5))
    ax3 = fig3.add_subplot(111)
    ax3.set_title("Тест 3: Цель окружена стеной")
    
    builder3 = GridGraphBuilder(5, 5, 0.0)
    graph3 = builder3.build((0, 0), (2, 2))
    target = Node((2, 2))
    
    # Изолируем цель
    for neighbor in list(graph3.children_of(target)):
        graph3._edges[neighbor].remove(target)
    graph3._edges[target].clear()
    
    path3, _ = bfs(graph3, Node((0, 0)), target)
    
    image = np.ones((5, 5, 3))
    image[1, 2] = image[3, 2] = image[2, 1] = image[2, 3] = (0, 0, 0) 
    ax3.imshow(image, origin="upper")
    ax3.scatter([0], [0], c='g', s=100, zorder=5)
    ax3.scatter([2], [2], c='b', s=100, zorder=5)
    
    # Вместо ax.text() используем подпись оси X (она не заденет края)
    if path3 is None:
        ax3.set_xlabel("Путь не найден (None)", color='red', fontsize=12, fontweight='bold')
    
    ax3.set_xticks([]); ax3.set_yticks([])
    
    plt.tight_layout()
    save_path3 = os.path.join(script_dir, "trivial_test_3_wall.png")
    plt.savefig(save_path3, dpi=300, bbox_inches="tight")
    print(f"[Сохранено] Тест 3 (Стена): {save_path3}")
    plt.show()




def visualize_search(
    builder: GridGraphBuilder,
    bfs_path: Optional[List[Node]],
    bfs_explored: Set[Node],
    dfs_path: Optional[List[Node]],
    dfs_explored: Set[Node],
) -> None:
    """Нарисовать два поля: слева — BFS, справа — DFS."""
    width, height = builder.width, builder.height

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    panels = [
        (axes[0], bfs_path, bfs_explored, "BFS"),
        (axes[1], dfs_path, dfs_explored, "DFS"),
    ]

    for ax, path, explored, title in panels:
        image = np.ones((height, width, 3), dtype=float)

        for x, y in builder.obstacles:
            image[y, x] = (0.05, 0.05, 0.05)

        for node in explored:
            if not isinstance(node.name, tuple):
                continue
            x, y = node.name
            if (x, y) not in builder.obstacles:
                image[y, x] = (1.0, 0.85, 0.55)

        ax.imshow(image, origin="upper")

        if path:
            xs = [node.name[0] for node in path if isinstance(node.name, tuple)]
            ys = [node.name[1] for node in path if isinstance(node.name, tuple)]
            ax.plot(xs, ys, color="red", linewidth=2.5, label="маршрут")

            start_x, start_y = path[0].name
            end_x, end_y = path[-1].name
            ax.scatter([start_x], [start_y], c="green", s=70, zorder=5, label="старт")
            ax.scatter([end_x], [end_y], c="blue", s=70, zorder=5, label="финиш")

        path_len = len(path) - 1 if path is not None else None
        ax.set_title(f"{title}: длина={path_len}, раскрыто={len(explored)}")
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_path_maze = os.path.join(script_dir, "maze_visualization.png")
    plt.savefig(save_path_maze, dpi=300, bbox_inches="tight")
    print(f"[Сохранено] Визуализация лабиринта: {save_path_maze}")
    
    plt.show()


def run_visualization_demo(
    size: int = 20,
    density: float = 0.2,
    seed: int = 42,
) -> None:
    """Демонстрационная визуализация BFS и DFS на одном лабиринте."""
    start_xy = (0, 0)
    end_xy = (size - 1, size - 1)

    builder = GridGraphBuilder(size, size, density, seed=seed)
    graph = builder.build(start=start_xy, end=end_xy)

    start = Node(start_xy)
    end = Node(end_xy)

    bfs_path, _, bfs_visited = bfs_explored(graph, start, end)
    dfs_path, _, dfs_visited, _ = dfs_explored(
        graph, start, end,
        order=[(1, 0), (0, 1), (-1, 0), (0, -1)],
        max_expanded=50_000,
    )

    visualize_search(
        builder=builder,
        bfs_path=bfs_path,
        bfs_explored=bfs_visited,
        dfs_path=dfs_path,
        dfs_explored=dfs_visited,
    )


# ============================================================
# 8. Главный блок
# ============================================================

if __name__ == "__main__":
    # Этап 3: Верификация
    run_city_validation()
    run_trivial_grid_tests()
    visualize_trivial_tests() # <-- ДОБАВЛЕН ВЫЗОВ ВИЗУАЛИЗАЦИИ ТЕСТОВ

    # Этап 4: Серия из 50 запусков
    run_grid_experiment(size=20, density=0.2, num_runs=50)

    # Этап 4: Влияние порядка обхода
    run_dfs_order_experiment(size=20, density=0.2, seed=42)

    # Этап 4: Сравнительный эксперимент
    run_comparison_experiment(
        sizes=(10, 20, 30),
        densities=(0.1, 0.2, 0.3, 0.4),
        runs_per_case=10,
    )

    # Этап 5: Визуализация лабиринта
    run_visualization_demo(size=20, density=0.2, seed=42)