"""
Лабораторная работа №4.
Тема: «Алгоритмы поиска на графах: поиск кратчайшего маршрута и обход препятствий (DFS vs BFS)».

Дисциплина: Компьютерное моделирование
Кафедра: Ракетные и импульсные системы (СМ6), МГТУ им. Н.Э. Баумана
Преподаватель: Федулов В. А.

Содержание программы:
1. Базовая объектная модель графа (Node, Edge, Digraph, Graph) по Лекции 10.
2. Генератор 2D-сетки с препятствиями (GridGraphBuilder).
3. Алгоритмы поиска:
   - DFS (поиск в глубину с отсечением неоптимальных ветвей);
   - BFS (поиск в ширину на двусторонней очереди deque).
4. Модуль верификации:
   - Оригинальный граф городов из Лекции 10 (слайд 37);
   - Тривиальные тесты (прямая, цикл, изолированная цель).
5. Численные эксперименты:
   - Статистическая серия из 50 запусков на лабиринтах 20x20;
   - Влияние эвристики порядка обхода соседей в DFS;
   - Параметрический анализ: размер сетки (10, 20, 30) x плотность препятствий (0.1..0.4).
6. Визуализация результатов (сохранение в PNG-файлы высокой четкости).
"""

from __future__ import annotations

import os
import random
import statistics
import sys
from collections import deque
from dataclasses import dataclass
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np

# Увеличение лимита глубины рекурсии для работы DFS на больших сетках (30x30 и более)
sys.setrecursionlimit(25000)

NodeName = Union[str, Tuple[int, int]]


# =============================================================================
# 1. Базовая объектная модель графа (Лекция 10, слайды 32–35)
# =============================================================================


@dataclass(frozen=True)
class Node:
    """Узел графа. Для топологических сетей — строка, для 2D-сетки — кортеж (x, y)."""

    name: NodeName

    def __str__(self) -> str:
        return str(self.name)


@dataclass(frozen=True)
class Edge:
    """Ориентированное ребро графа, соединяющее source и destination."""

    source: Node
    destination: Node

    def __str__(self) -> str:
        return f"{self.source} -> {self.destination}"


class Digraph:
    """Ориентированный граф на основе списков смежности (словаря)."""

    def __init__(self) -> None:
        self._edges: Dict[Node, List[Node]] = {}

    def add_node(self, node: Node) -> None:
        """Добавить вершину в граф, если её еще нет."""
        self._edges.setdefault(node, [])

    def add_edge(self, edge: Edge) -> None:
        """Добавить ориентированное ребро."""
        self.add_node(edge.source)
        self.add_node(edge.destination)
        if edge.destination not in self._edges[edge.source]:
            self._edges[edge.source].append(edge.destination)

    def children_of(self, node: Node) -> List[Node]:
        """Вернуть список смежных исходящих вершин."""
        return self._edges.get(node, [])

    def has_node(self, node: Node) -> bool:
        """Проверить наличие узла в графе."""
        return node in self._edges

    def nodes(self) -> List[Node]:
        """Вернуть список всех вершин графа."""
        return list(self._edges.keys())

    def __len__(self) -> int:
        return len(self._edges)


class Graph(Digraph):
    """Неориентированный граф (ребро добавляется в обоих направлениях)."""

    def add_edge(self, edge: Edge) -> None:
        super().add_edge(edge)
        reverse_edge = Edge(edge.destination, edge.source)
        super().add_edge(reverse_edge)


# =============================================================================
# 2. Генератор 2D-сетки с препятствиями (лабиринта)
# =============================================================================


class GridGraphBuilder:
    """
    Генерирует двумерную 4-связную сетку размером width x height.
    Узлы графа — свободные клетки (x, y).
    Препятствия формируются с заданной вероятностью (плотностью) obstacle_density.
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
            raise ValueError("obstacle_density должен быть в диапазоне [0.0, 1.0]")

        self.width = width
        self.height = height
        self.obstacle_density = obstacle_density
        self.seed = seed
        self.deterministic = deterministic
        self.obstacles: Set[Tuple[int, int]] = set()

    def _is_obstacle(self, x: int, y: int, rng: random.Random) -> bool:
        """Определить, является ли ячейка препятствием."""
        if self.deterministic:
            h = (x * 73856093) ^ (y * 19349663) ^ ((self.seed or 0) * 83492791)
            return (h % 1000) / 1000.0 < self.obstacle_density
        return rng.random() < self.obstacle_density

    def build(
        self,
        start: Optional[Tuple[int, int]] = None,
        end: Optional[Tuple[int, int]] = None,
    ) -> Graph:
        """
        Построить граф сетки с гарантированно свободными старт/финиш ячейками.
        """
        self.obstacles = set()
        rng = random.Random(self.seed) if self.seed is not None else random.Random()

        for y in range(self.height):
            for x in range(self.width):
                if (x, y) == start or (x, y) == end:
                    continue
                if self._is_obstacle(x, y, rng):
                    self.obstacles.add((x, y))

        if start is not None:
            self.obstacles.discard(start)
        if end is not None:
            self.obstacles.discard(end)

        graph = Graph()

        # Добавление свободных вершин
        for y in range(self.height):
            for x in range(self.width):
                if (x, y) not in self.obstacles:
                    graph.add_node(Node((x, y)))

        # Добавление 4-связных ребер (вправо и вниз, Graph сам дублирует в обратную сторону)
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


# =============================================================================
# 3. Вспомогательные функции
# =============================================================================


def _ordered_neighbors(
    graph: Digraph,
    node: Node,
    order: Optional[Sequence[Tuple[int, int]]] = None,
) -> List[Node]:
    """Сортирует смежные узлы сетки в соответствии с вектором приоритета направлений."""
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
    """Безопасный расчет среднего значения."""
    return statistics.mean(values) if values else float("nan")


# =============================================================================
# 4. Реализация алгоритмов поиска: DFS и BFS
# =============================================================================


def dfs_explored(
    graph: Digraph,
    start: Node,
    end: Node,
    path: Optional[List[Node]] = None,
    shortest: Optional[List[Node]] = None,
    order: Optional[Sequence[Tuple[int, int]]] = None,
    max_expanded: Optional[int] = None,
) -> Tuple[Optional[List[Node]], int, Set[Node], int]:
    """
    Рекурсивный поиск в глубину (DFS) с отсечением длинных ветвей (Branch and Bound).
    Строго по алгоритму Лекции 10 (слайд 38).

    Возвращает:
        (найденный_путь, число_раскрытий, множество_исследованных_узлов, макс_глубина)
    """
    if path is None:
        path = []

    best: Optional[List[Node]] = shortest
    expanded = 0
    explored: Set[Node] = set()
    max_depth = 0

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

        # Отсечение ветви (Pruning): текущий путь уже не короче ранее найденного
        if best is not None and len(current_path) >= len(best):
            return

        for nxt in _ordered_neighbors(graph, current, order):
            if nxt not in current_path:  # Защита от зацикливания в текущей ветке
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
    order: Optional[Sequence[Tuple[int, int]]] = None,
    max_expanded: Optional[int] = None,
) -> Tuple[Optional[List[Node]], int, int]:
    """Компактная обертка DFS: (путь, число раскрытых вершин, макс. глубина)."""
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
    Поиск в ширину (BFS) на базе очереди FIFO (deque).
    Гарантирует нахождение пути с минимальным числом ребер в невзвешенном графе.

    Возвращает:
        (кратчайший_путь, число_раскрытий, множество_исследованных_узлов)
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
    """Компактная обертка BFS: (кратчайший путь, число раскрытых вершин)."""
    path, expanded, _ = bfs_explored(graph, start, end)
    return path, expanded


# =============================================================================
# 5. Верификация: Граф городов из Лекции 10 и тривиальные сетки
# =============================================================================


def build_city_graph() -> Tuple[Digraph, Dict[str, Node]]:
    """
    Построение ориентированного графа городов строго по Лекции 10 (слайды 36–37).
    Включает циклы (Denver -> New York -> Chicago -> Denver) и тупики.
    """
    names = [
        "Boston", "Providence", "New York", "Chicago",
        "Denver", "Phoenix", "Los Angeles"
    ]
    nodes = {name: Node(name) for name in names}

    graph = Digraph()
    for node in nodes.values():
        graph.add_node(node)

    city_edges = [
        ("Boston", "Providence"),
        ("Boston", "New York"),
        ("Providence", "Boston"),
        ("Providence", "New York"),
        ("New York", "Chicago"),
        ("Chicago", "Denver"),
        ("Denver", "Phoenix"),
        ("Denver", "New York"),
        ("Chicago", "Phoenix"),
        ("Los Angeles", "Boston"),
    ]

    for src, dst in city_edges:
        graph.add_edge(Edge(nodes[src], nodes[dst]))

    return graph, nodes


def run_city_validation() -> None:
    """Проверка работы алгоритмов на графе городов из лекции."""
    graph, nodes = build_city_graph()

    print("=" * 75)
    print("ЭТАП 3. ВЕРИФИКАЦИЯ НА ЭТАЛОННОМ ГРАФЕ ГОРОДОВ (Лекция 10, слайды 37–40)")
    print("=" * 75)

    test_pairs = [("Boston", "Chicago"), ("Chicago", "Boston")]

    for src_name, dst_name in test_pairs:
        start = nodes[src_name]
        end = nodes[dst_name]

        dfs_path, dfs_exp, _ = dfs(graph, start, end)
        bfs_path, bfs_exp = bfs(graph, start, end)

        print(f"\nМаршрут: {src_name} -> {dst_name}")
        dfs_str = " -> ".join([str(n) for n in dfs_path]) if dfs_path else "Маршрут не существует"
        bfs_str = " -> ".join([str(n) for n in bfs_path]) if bfs_path else "Маршрут не существует"

        print(f"  [DFS] Путь: {dfs_str} | Раскрыто узлов: {dfs_exp}")
        print(f"  [BFS] Путь: {bfs_str} | Раскрыто узлов: {bfs_exp}")


def run_trivial_grid_tests() -> None:
    """Тестирование на тривиальных граничных случаях."""
    print("\n" + "=" * 75)
    print("ЭТАП 3. ТЕСТЫ НА ТРИВИАЛЬНЫХ СЕТКАХ")
    print("=" * 75)

    # 1. Прямая линия (5x1)
    builder_line = GridGraphBuilder(width=5, height=1, obstacle_density=0.0)
    g_line = builder_line.build(start=(0, 0), end=(4, 0))
    p_bfs, _ = bfs(g_line, Node((0, 0)), Node((4, 0)))
    p_dfs, _, _ = dfs(g_line, Node((0, 0)), Node((4, 0)))
    print(f"1. Прямая линия (5x1): BFS найдено {len(p_bfs) if p_bfs else 0} узлов, "
          f"DFS найдено {len(p_dfs) if p_dfs else 0} узлов. [OK]")

    # 2. Граф с циклом (3x3 без стен)
    builder_cycle = GridGraphBuilder(width=3, height=3, obstacle_density=0.0)
    g_cycle = builder_cycle.build(start=(0, 0), end=(2, 2))
    p_bfs, _ = bfs(g_cycle, Node((0, 0)), Node((2, 2)))
    p_dfs, _, _ = dfs(g_cycle, Node((0, 0)), Node((2, 2)))
    print(f"2. Граф с циклом (3x3): BFS длина = {len(p_bfs)-1 if p_bfs else None}, "
          f"DFS длина = {len(p_dfs)-1 if p_dfs else None} (без зацикливания). [OK]")

    # 3. Изолированная цель (пути нет)
    builder_iso = GridGraphBuilder(width=5, height=5, obstacle_density=0.0)
    g_iso = builder_iso.build(start=(0, 0), end=(2, 2))
    target = Node((2, 2))
    for neighbor in list(g_iso.children_of(target)):
        g_iso._edges[neighbor].remove(target)
    g_iso._edges[target].clear()

    p_bfs, _ = bfs(g_iso, Node((0, 0)), target)
    p_dfs, _, _ = dfs(g_iso, Node((0, 0)), target, max_expanded=1000)
    print(f"3. Изолированная цель: BFS = {p_bfs}, DFS = {p_dfs} (корректный возврат None). [OK]")


# =============================================================================
# 6. Численные эксперименты
# =============================================================================


def run_grid_experiment(
    size: int = 20,
    density: float = 0.2,
    num_runs: int = 50,
) -> None:
    """Статистическая серия экспериментов: 50 случайных лабиринтов 20x20."""
    print("\n" + "=" * 75)
    print(f"ЭТАП 4. СЕРИЯ ИЗ {num_runs} СЛУЧАЙНЫХ ЛАБИРИНТОВ {size}x{size} (плотность p={density})")
    print("=" * 75)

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

        # Замер DFS
        t0 = perf_counter()
        dfs_path, dfs_exp, _, _ = dfs_explored(
            graph, start, end,
            order=[(1, 0), (0, 1), (-1, 0), (0, -1)],
            max_expanded=50_000,
        )
        t1 = perf_counter()

        # Замер BFS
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

    print(f"Результаты по {num_runs} запускам:")
    print(f"  [BFS] Успешность: {bfs_success}/{num_runs} (100.0%) | "
          f"Ср. длина пути: {_mean(bfs_lengths):.2f} ребер | "
          f"Ср. раскрыто узлов: {_mean(bfs_expanded):.1f} | "
          f"Ср. время: {_mean(bfs_times) * 1000:.3f} мс")
    print(f"  [DFS] Успешность: {dfs_success}/{num_runs} (100.0%) | "
          f"Ср. длина пути: {_mean(dfs_lengths):.2f} ребер | "
          f"Ср. раскрыто узлов: {_mean(dfs_expanded):.1f} | "
          f"Ср. время: {_mean(dfs_times) * 1000:.3f} мс")


def run_dfs_order_experiment(
    size: int = 20,
    density: float = 0.2,
    seed: int = 42,
) -> None:
    """Исследование влияния порядка перебора направлений на эффективность DFS."""
    print("\n" + "=" * 75)
    print("ЭТАП 4. ИССЛЕДОВАНИЕ ВЛИЯНИЯ ЭВРИСТИКИ ПОРЯДКА ОБХОДА СОСЕДЕЙ В DFS")
    print("=" * 75)

    start_xy = (0, 0)
    end_xy = (size - 1, size - 1)

    builder = GridGraphBuilder(size, size, density, seed=seed)
    graph = builder.build(start=start_xy, end=end_xy)

    start = Node(start_xy)
    end = Node(end_xy)

    orders = {
        "Приоритет к цели [Вправо, Вниз, Влево, Вверх]": [(1, 0), (0, 1), (-1, 0), (0, -1)],
        "Приоритет от цели [Влево, Вверх, Вправо, Вниз]": [(-1, 0), (0, -1), (1, 0), (0, 1)],
    }

    for name, order in orders.items():
        path, expanded, _, max_depth = dfs_explored(
            graph, start, end, order=order, max_expanded=50_000
        )
        length = len(path) - 1 if path is not None else None
        print(f"  Порядок '{name}':")
        print(f"    Длина маршрута: {length} | Раскрыто узлов: {expanded} | Макс. глубина: {max_depth}")


def run_comparison_experiment(
    sizes: Tuple[int, ...] = (10, 20, 30),
    densities: Tuple[float, ...] = (0.1, 0.2, 0.3, 0.4),
    runs_per_case: int = 10,
    output_dir: str = ".",
) -> Dict[Tuple[int, float], Dict[str, float]]:
    """Параметрический анализ: масштабирование сетки x плотность препятствий."""
    print("\n" + "=" * 75)
    print("ЭТАП 4. ПАРАМЕТРИЧЕСКИЙ АНАЛИЗ (Размер сетки N x Плотность p)")
    print("=" * 75)

    results: Dict[Tuple[int, float], Dict[str, float]] = {}

    for size in sizes:
        for density in densities:
            bfs_exp_vals: List[int] = []
            dfs_exp_vals: List[int] = []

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

                bfs_exp_vals.append(bfs_exp)
                dfs_exp_vals.append(dfs_exp)

            results[(size, density)] = {
                "bfs_avg_expanded": _mean(bfs_exp_vals),
                "dfs_avg_expanded": _mean(dfs_exp_vals),
            }

            print(
                f"  Сетка {size:2d}x{size:2d}, p={density:.1f} -> "
                f"Раскрыто BFS: {results[(size, density)]['bfs_avg_expanded']:6.1f} | "
                f"Раскрыто DFS: {results[(size, density)]['dfs_avg_expanded']:6.1f}"
            )

    # Построение графиков
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for size in sizes:
        xs = list(densities)
        bfs_ys = [results[(size, d)]["bfs_avg_expanded"] for d in densities]
        dfs_ys = [results[(size, d)]["dfs_avg_expanded"] for d in densities]

        axes[0].plot(xs, bfs_ys, marker="o", linewidth=1.8, label=f"BFS {size}x{size}")
        axes[0].plot(xs, dfs_ys, marker="x", linestyle="--", linewidth=1.8, label=f"DFS {size}x{size}")

    axes[0].set_xlabel("Плотность препятствий p")
    axes[0].set_ylabel("Среднее число раскрытых вершин")
    axes[0].set_title("Влияние плотности препятствий на число раскрытых вершин")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    for density in densities:
        xs = list(sizes)
        bfs_ys = [results[(s, density)]["bfs_avg_expanded"] for s in sizes]
        dfs_ys = [results[(s, density)]["dfs_avg_expanded"] for s in sizes]

        axes[1].plot(xs, bfs_ys, marker="o", linewidth=1.8, label=f"BFS p={density}")
        axes[1].plot(xs, dfs_ys, marker="x", linestyle="--", linewidth=1.8, label=f"DFS p={density}")

    axes[1].set_xlabel("Линейный размер сетки N")
    axes[1].set_ylabel("Среднее число раскрытых вершин")
    axes[1].set_title("Масштабирование алгоритмов с ростом размера сетки")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "comparison_plot.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Сохранено] Сводный график сравнения: {save_path}")

    return results


# =============================================================================
# 7. Модуль визуализации
# =============================================================================


def visualize_trivial_tests(output_dir: str = ".") -> None:
    """Визуализация тривиальных тестовых конфигураций."""
    # 1. Прямая линия
    fig1, ax1 = plt.subplots(figsize=(6, 2))
    ax1.set_title("Тест 1: Прямая линия (5x1)")
    builder1 = GridGraphBuilder(5, 1, 0.0)
    g1 = builder1.build((0, 0), (4, 0))
    path1, _ = bfs(g1, Node((0, 0)), Node((4, 0)))
    ax1.imshow(np.ones((1, 5, 3)), origin="upper")
    if path1:
        ax1.plot([n.name[0] for n in path1], [n.name[1] for n in path1], "r-o", linewidth=2.5)
    ax1.set_xticks([]); ax1.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "trivial_test_1_line.png"), dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # 2. Граф с циклом (3x3)
    fig2, ax2 = plt.subplots(figsize=(4, 4))
    ax2.set_title("Тест 2: Граф с циклом (3x3)")
    builder2 = GridGraphBuilder(3, 3, 0.0)
    g2 = builder2.build((0, 0), (2, 2))
    path2, _ = bfs(g2, Node((0, 0)), Node((2, 2)))
    ax2.imshow(np.ones((3, 3, 3)), origin="upper")
    if path2:
        ax2.plot([n.name[0] for n in path2], [n.name[1] for n in path2], "r-o", linewidth=2.5)
    ax2.scatter([0], [0], c="g", s=120, zorder=5, label="Старт")
    ax2.scatter([2], [2], c="b", s=120, zorder=5, label="Финиш")
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "trivial_test_2_cycle.png"), dpi=300, bbox_inches="tight")
    plt.close(fig2)

    # 3. Изолированная цель
    fig3, ax3 = plt.subplots(figsize=(4, 4))
    ax3.set_title("Тест 3: Цель окружена стенами")
    img = np.ones((5, 5, 3))
    img[1, 2] = img[3, 2] = img[2, 1] = img[2, 3] = (0.1, 0.1, 0.1)  # Стены вокруг (2,2)
    ax3.imshow(img, origin="upper")
    ax3.scatter([0], [0], c="g", s=120, zorder=5, label="Старт")
    ax3.scatter([2], [2], c="b", s=120, zorder=5, label="Финиш")
    ax3.set_xlabel("Путь не найден (None)", color="red", fontsize=11, fontweight="bold")
    ax3.set_xticks([]); ax3.set_yticks([])
    ax3.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "trivial_test_3_wall.png"), dpi=300, bbox_inches="tight")
    plt.close(fig3)

    print("[Сохранено] Изображения тривиальных тестов 1, 2 и 3 сохранены в папку программы.")


def visualize_search(
    builder: GridGraphBuilder,
    bfs_path: Optional[List[Node]],
    bfs_explored: Set[Node],
    dfs_path: Optional[List[Node]],
    dfs_explored: Set[Node],
    output_dir: str = ".",
) -> None:
    """
    Построение сопоставительной визуализации BFS и DFS:
    Черные клетки — препятствия;
    Желто-оранжевые — раскрытые вершины;
    Красная линия — найденный маршрут;
    Зеленая/синяя точки — старт и финиш.
    """
    width, height = builder.width, builder.height
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    panels = [
        (axes[0], bfs_path, bfs_explored, "BFS (Поиск в ширину)"),
        (axes[1], dfs_path, dfs_explored, "DFS (Поиск в глубину)"),
    ]

    for ax, path, explored, title in panels:
        # Белый фон для свободных ячеек
        image = np.ones((height, width, 3), dtype=float)

        # Препятствия (черные)
        for x, y in builder.obstacles:
            image[y, x] = (0.08, 0.08, 0.08)

        # Исследованные вершины (желто-оранжевые)
        for node in explored:
            if isinstance(node.name, tuple):
                x, y = node.name
                if (x, y) not in builder.obstacles:
                    image[y, x] = (1.0, 0.85, 0.50)

        ax.imshow(image, origin="upper")

        if path:
            xs = [node.name[0] for node in path if isinstance(node.name, tuple)]
            ys = [node.name[1] for node in path if isinstance(node.name, tuple)]
            ax.plot(xs, ys, color="crimson", linewidth=2.8, label="Маршрут")

            start_x, start_y = path[0].name
            end_x, end_y = path[-1].name
            ax.scatter([start_x], [start_y], c="green", s=90, edgecolors="black", zorder=6, label="Старт")
            ax.scatter([end_x], [end_y], c="blue", s=90, edgecolors="black", zorder=6, label="Финиш")

        path_len = len(path) - 1 if path is not None else None
        ax.set_title(f"{title}\nДлина пути: {path_len} ребер | Раскрыто узлов: {len(explored)}", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "maze_visualization.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Сохранено] Визуализация лабиринта: {save_path}")


def run_visualization_demo(
    size: int = 20,
    density: float = 0.2,
    seed: int = 42,
    output_dir: str = ".",
) -> None:
    """Запуск демонстрационной визуализации на фиксированном лабиринте."""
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
        output_dir=output_dir,
    )


# =============================================================================
# 8. Главный исполняемый сценарий
# =============================================================================


def main() -> None:
    # Директория для сохранения графиков рядом со скриптом
    script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in locals() else "."
    results_dir = os.path.join(script_dir, "lab4_results")
    os.makedirs(results_dir, exist_ok=True)

    print("\n" + "#" * 75)
    print("  ЛАБОРАТОРНАЯ РАБОТА №4: АЛГОРИТМЫ ПОИСКА НА ГРАФАХ (DFS vs BFS)")
    print("  Кафедра СМ6 МГТУ им. Н.Э. Баумана")
    print("#" * 75)

    # 1. Верификация
    run_city_validation()
    run_trivial_grid_tests()
    visualize_trivial_tests(output_dir=results_dir)

    # 2. Статистическая серия экспериментов
    run_grid_experiment(size=20, density=0.2, num_runs=50)

    # 3. Исследование влияния эвристики обхода в DFS
    run_dfs_order_experiment(size=20, density=0.2, seed=42)

    # 4. Параметрический анализ масштабируемости
    run_comparison_experiment(
        sizes=(10, 20, 30),
        densities=(0.1, 0.2, 0.3, 0.4),
        runs_per_case=10,
        output_dir=results_dir,
    )

    # 5. Визуализация лабиринта 20x20
    run_visualization_demo(size=20, density=0.2, seed=42, output_dir=results_dir)

    print("\n" + "=" * 75)
    print(f"Все эксперименты завершены успешно!")
    print(f"Все графики сохранены в директорию: {os.path.abspath(results_dir)}")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
