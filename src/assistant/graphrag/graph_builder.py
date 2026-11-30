"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import Entity, ExtractionResult


def _touch(graph: nx.DiGraph, entity: Entity, chunk_id: str) -> None:
    if entity.node_id not in graph:
        graph.add_node(entity.node_id, type=entity.type, name=entity.name, sources=[])
    sources = graph.nodes[entity.node_id]["sources"]
    if chunk_id not in sources:
        sources.append(chunk_id)


def _resolve_replacements(graph: nx.DiGraph) -> int:
    conflicts = 0
    for source, target, data in list(graph.edges(data=True)):
        if data["type"] != "REPLACED_BY" or source >= target or not graph.has_edge(target, source):
            continue
        conflicts += 1
        forward, backward = data["weight"], graph.edges[target, source]["weight"]
        if forward <= backward:
            graph.remove_edge(source, target)
        if backward <= forward:
            graph.remove_edge(target, source)
    return conflicts


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    graph = nx.DiGraph(conflicts=0)
    for result in results:
        for entity in result.entities:
            _touch(graph, entity, result.chunk_id)
        for relation in result.relations:
            if not relation.matches_schema() or relation.subject == relation.object:
                continue
            _touch(graph, relation.subject, result.chunk_id)
            _touch(graph, relation.object, result.chunk_id)
            source, target = relation.subject.node_id, relation.object.node_id
            if not graph.has_edge(source, target):
                graph.add_edge(source, target, type=relation.type, weight=0, sources=[])
            edge = graph.edges[source, target]
            if result.chunk_id not in edge["sources"]:
                edge["sources"].append(result.chunk_id)
                edge["weight"] = len(edge["sources"])
    for _, attrs in graph.nodes(data=True):
        attrs["sources"].sort()
    for _, _, attrs in graph.edges(data=True):
        attrs["sources"].sort()
    graph.graph["conflicts"] = _resolve_replacements(graph)
    return graph
