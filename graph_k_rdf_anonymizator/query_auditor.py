from rdflib import Graph

query = """
prefix foaf: <http://xmlns.com/foaf/0.1/>
prefix ex: <http://www.examplepreamble.org/>
SELECT ?age ?based_near (COUNT(DISTINCT ?disease) AS ?distinct_count)
WHERE {
  ?person a foaf:Person ;
          foaf:age ?age ;
          foaf:based_near ?based_near ;
          ex:has_disease ?disease .
}
GROUP BY ?age ?based_near
ORDER BY ASC(?distinct_count)
"""

def load_graph_data(path: str = "./data/anonymized_graphs/graph_generator_test_1000_20260528094108.txt", fmt: str = "turtle"):
    graph = Graph()
    print(f"Info: Loading data from {path}...")

    graph.parse(path, format=fmt)

    print(f"Info: Loaded {len(graph)} triples.\n")

    return graph

if __name__ == "__main__":
    graph = load_graph_data("./data/anonymized_graphs/graph_generator_test_1000_20260528094108.txt", fmt="turtle")
    print("Graph data loaded successfully.")

    print("Executing query...")
    results = graph.query(query)
    print("Query executed successfully. Results:")
    for row in results:
        print(f"Age: {row.age}, Based Near: {row.based_near}, Distinct Ages: {row.distinct_count}")

