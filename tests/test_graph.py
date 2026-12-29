import networkx as nx

from deep_image_matching.graph import save_output_graph


def test_save_output_graph_uses_bundled_template(tmp_path):
    graph = nx.Graph()
    graph.add_node(1, title="image_001.jpg")
    graph.add_edge(1, 2)

    output = tmp_path / "graph.html"
    save_output_graph(graph, output)

    html = output.read_text(encoding="utf-8")
    assert 'id="sidePanel"' in html
    assert "image_001.jpg" in html
