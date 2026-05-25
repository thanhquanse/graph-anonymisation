#!/bin/bash

# k=3, l=2 distinct diversity, no t-closeness
python graph_k_rdf_anonymizator/main.py \
  --graph_file 'data/generated_graphs/my_graph.txt' \
  --attributes 'age' 'based_near' \
  --hierarchies 'data/inputs/hierarchies/age.csv' 'data/inputs/hierarchies/austrian_cities.csv' \
  --unidirectional_connections 'currentProject' 'Organization' \
  --bidirectional_connections 'knows' 'callTo' \
  --k '3' \
  --l '2' \
  --l_type 'distinct' \
  --sensitive_attributes 'has_disease'

# k=3, l=2, t=0.2 t-closeness on numerical age
python graph_k_rdf_anonymizator/main.py \
  --graph_file 'data/generated_graphs/my_graph.txt' \
  --attributes 'age' 'based_near' \
  --hierarchies 'data/inputs/hierarchies/age.csv' 'data/inputs/hierarchies/austrian_cities.csv' \
  --unidirectional_connections 'currentProject' 'Organization' \
  --bidirectional_connections 'knows' 'callTo' \
  --k '3' --l '2' --t '0.2' \
  --l_type 'entropy' \
  --attr_types '{"age":"numerical"}' \
  --sensitive_attributes 'age' 'has_disease'