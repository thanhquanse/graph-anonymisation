#!/usr/bin/env python3
"""
KG Privacy Auditor
Measures achieved k, l, and t on an anonymized RDF knowledge graph.
"""

from rdflib import Graph, Namespace, URIRef, Literal
from rdflib.namespace import FOAF, RDF
from collections import defaultdict, Counter
import math
import sys


# ============================================================================
# 1. HELPER: Extract equivalence classes by QI values
# ============================================================================

def get_equivalence_classes(graph, qi_properties):
    """
    Groups nodes (foaf:Person or any rdf:type) by their quasi-identifier values.
    qi_properties: list of RDF property URIs used as QIs, e.g.:
        [FOAF.age, FOAF.based_near, URIRef('http://ex.org/has_zip')]

    Returns: dict[(val1, val2, ...)] -> list[node_uri]
    """
    # SPARQL: grab every node that has at least one QI property
    # and all its QI values.
    values = ", ".join(f"?{p.split('/')[-1].split('#')[-1]}_val"
                      for p in qi_properties)

    # Build dynamic SPARQL
    triples = ""
    selects = []
    for i, prop in enumerate(qi_properties):
        var = f"val_{i}"
        selects.append(f"(GROUP_CONCAT(DISTINCT STR(?{var}); separator='|') AS ?{var}_agg)")
        triples += f"  OPTIONAL {{ ?node <{prop}> ?{var} }} .\n"

    query = f"""
    SELECT ?node { ' '.join(selects) }
    WHERE {{
      ?node a foaf:Person .
      {triples}
    }}
    GROUP BY ?node
    """

    classes = defaultdict(list)
    for row in graph.query(query):
        node = row[0]
        # Build tuple key from aggregated QI values
        key_parts = []
        for i in range(len(qi_properties)):
            val = row[i + 1]
            if val is None:
                key_parts.append("__MISSING__")
            else:
                key_parts.append(str(val))
        key = tuple(key_parts)
        classes[key].append(node)

    return classes


# ============================================================================
# 2. K-ANONYMITY: Minimum equivalence class size
# ============================================================================

def detect_k_anonymity(graph, qi_properties, verbose=False):
    """
    Returns the achieved k (minimum group size) and all group sizes.
    """
    classes = get_equivalence_classes(graph, qi_properties)
    sizes = [len(members) for members in classes.values()]
    k_achieved = min(sizes) if sizes else 0

    if verbose:
        print(f"[k-anonymity] Number of equivalence classes: {len(classes)}")
        print(f"[k-anonymity] Class sizes: min={min(sizes)}, max={max(sizes)}, "
              f"avg={sum(sizes)/len(sizes):.1f}")
        print(f"[k-anonymity] Achieved k = {k_achieved}")

    return k_achieved, sizes, classes


# ============================================================================
# 3. L-DIVERSITY
# ============================================================================

def _get_sensitive_values(graph, node, sensitive_property):
    """Return list of sensitive values for a node (handles multivalued)."""
    vals = []
    for _, _, obj in graph.triples((node, sensitive_property, None)):
        if isinstance(obj, Literal):
            vals.append(str(obj))
        elif isinstance(obj, URIRef):
            vals.append(str(obj))
    return vals


def detect_l_distinct(graph, qi_properties, sensitive_property, verbose=False):
    """
    Distinct l-diversity: minimum number of distinct sensitive values per class.
    """
    classes = get_equivalence_classes(graph, qi_properties)
    min_l = float('inf')
    worst_group = None

    for qi_key, members in classes.items():
        distinct = set()
        for person in members:
            distinct.update(_get_sensitive_values(graph, person, sensitive_property))
        # Suppressed values count as a category
        l_here = len(distinct)
        if l_here < min_l:
            min_l = l_here
            worst_group = qi_key

    if verbose:
        print(f"[l-diversity distinct] Achieved l = {min_l}")
        if worst_group:
            print(f"[l-diversity distinct] Worst group QIs: {worst_group}")

    return min_l, classes


def detect_l_entropy(graph, qi_properties, sensitive_property, verbose=False):
    """
    Entropy l-diversity: H(S) >= log(l)  =>  l <= exp(H).
    Returns the minimum exp(entropy) across all classes (i.e., the tightest bound).
    """
    classes = get_equivalence_classes(graph, qi_properties)
    min_exp_h = float('inf')
    worst_group = None

    for qi_key, members in classes.items():
        values = []
        for person in members:
            values.extend(_get_sensitive_values(graph, person, sensitive_property))

        if not values:
            continue  # empty group, skip

        counts = Counter(values)
        total = len(values)
        entropy = -sum((c / total) * math.log(c / total) for c in counts.values())
        exp_h = math.exp(entropy)

        if exp_h < min_exp_h:
            min_exp_h = exp_h
            worst_group = qi_key

    if verbose:
        print(f"[l-diversity entropy] Minimum exp(H) = {min_exp_h:.3f}")
        print(f"[l-diversity entropy] Achieved l <= {math.floor(min_exp_h)} "
              f"(i.e., entropy supports at most l={math.floor(min_exp_h)})")
        if worst_group:
            print(f"[l-diversity entropy] Worst group QIs: {worst_group}")

    return min_exp_h, worst_group


def detect_l_recursive(graph, qi_properties, sensitive_property, c=1.5, verbose=False):
    """
    Recursive (c,l)-diversity: r_1 < c * sum(r_l ... r_m).
    Returns the minimum l that each class satisfies for the given c.
    """
    classes = get_equivalence_classes(graph, qi_properties)
    min_achieved_l = float('inf')
    worst_group = None

    for qi_key, members in classes.items():
        values = []
        for person in members:
            values.extend(_get_sensitive_values(graph, person, sensitive_property))

        if not values:
            continue

        counts = sorted(Counter(values).values(), reverse=True)
        # Find max l such that r_1 < c * sum(r_{l-1} ... end)
        max_l_for_group = 1
        for candidate_l in range(2, len(counts) + 1):
            r1 = counts[0]
            tail = sum(counts[candidate_l - 1:])
            if tail > 0 and r1 < c * tail:
                max_l_for_group = candidate_l
            else:
                break

        if max_l_for_group < min_achieved_l:
            min_achieved_l = max_l_for_group
            worst_group = qi_key

    if verbose:
        print(f"[l-diversity recursive] Achieved (c={c}) l = {min_achieved_l}")
        if worst_group:
            print(f"[l-diversity recursive] Worst group QIs: {worst_group}")

    return min_achieved_l, worst_group


# ============================================================================
# 4. T-CLOSENESS (EMD)
# ============================================================================

def _distribution(values):
    """{value: probability} from a list of values."""
    if not values:
        return {}
    c = Counter(values)
    total = len(values)
    return {k: v / total for k, v in c.items()}


def _emd_numerical(group_dist, global_dist):
    """EMD for 1D numerical: integral of |CDF diff|."""
    all_vals = sorted(set(group_dist.keys()) | set(global_dist.keys()),
                      key=lambda x: float(x))
    cdf_g = 0.0
    cdf_gl = 0.0
    emd = 0.0
    for v in all_vals:
        cdf_g += group_dist.get(v, 0.0)
        cdf_gl += global_dist.get(v, 0.0)
        emd += abs(cdf_g - cdf_gl)
    return emd


def _emd_categorical(group_dist, global_dist):
    """Total variation distance (EMD with ground distance = 1)."""
    cats = set(group_dist.keys()) | set(global_dist.keys())
    return 0.5 * sum(abs(group_dist.get(c, 0.0) - global_dist.get(c, 0.0)) for c in cats)


def detect_t_closeness(graph, qi_properties, sensitive_property,
                       attr_type='categorical', verbose=False):
    """
    Computes achieved t (max EMD) per equivalence class vs. global distribution.
    IMPORTANT: This uses the GLOBAL distribution of the ANONYMIZED graph.
    If suppression/generalization changed the global distribution, this does NOT
    verify the original t-closeness against the raw data.
    """
    classes = get_equivalence_classes(graph, qi_properties)

    # Global distribution from the anonymized graph
    all_values = []
    for members in classes.values():
        for person in members:
            all_values.extend(_get_sensitive_values(graph, person, sensitive_property))
    global_dist = _distribution(all_values)

    max_t = 0.0
    worst_group = None

    for qi_key, members in classes.items():
        group_vals = []
        for person in members:
            group_vals.extend(_get_sensitive_values(graph, person, sensitive_property))
        g_dist = _distribution(group_vals)

        if attr_type == 'numerical':
            # Convert keys to float
            try:
                g_d = {float(k): v for k, v in g_dist.items()}
                gl_d = {float(k): v for k, v in global_dist.items()}
                emd = _emd_numerical(g_d, gl_d)
            except ValueError:
                emd = _emd_categorical(g_dist, global_dist)
        else:
            emd = _emd_categorical(g_dist, global_dist)

        if emd > max_t:
            max_t = emd
            worst_group = qi_key

    if verbose:
        print(f"[t-closeness] Max EMD (vs. anonymized global) = {max_t:.4f}")
        print(f"[t-closeness] Achieved t = {max_t:.4f} (lower is better privacy)")
        if worst_group:
            print(f"[t-closeness] Worst group QIs: {worst_group}")

    return max_t, worst_group, global_dist


# ============================================================================
# 5. MAIN / CLI
# ============================================================================

def main():
    if len(sys.argv) < 2:
        print("Usage: python kg_privacy_auditor.py <anonymized.ttl> "
              "[--qi URI1 URI2 ...] [--sensitive URI] [--l_type distinct|entropy|recursive]")
        sys.exit(1)

    ttl_file = sys.argv[1]

    # Default properties for sbaresearch FOAF output
    EX = Namespace("http://xmlns.com/foaf/0.1/")
    qi_props = [FOAF.age, FOAF.based_near]
    sens_prop = EX.age #EX.has_disease
    l_type = 'distinct'

    # Very crude arg parsing
    args = sys.argv[2:]
    if '--qi' in args:
        idx = args.index('--qi')
        # In real usage you'd parse URI strings here
        pass
    if '--sensitive' in args:
        idx = args.index('--sensitive')
        # parse
        pass
    if '--l_type' in args:
        idx = args.index('--l_type')
        l_type = args[idx + 1]

    g = Graph()
    g.parse(ttl_file, format="turtle")

    print("=" * 60)
    print("KG Privacy Audit Report")
    print("=" * 60)

    # k
    k_achieved, _, _ = detect_k_anonymity(g, qi_props, verbose=True)

    # l
    if l_type == 'distinct':
        l_achieved, _ = detect_l_distinct(g, qi_props, sens_prop, verbose=True)
    elif l_type == 'entropy':
        detect_l_entropy(g, qi_props, sens_prop, verbose=True)
    elif l_type == 'recursive':
        detect_l_recursive(g, qi_props, sens_prop, c=1.5, verbose=True)

    # t (categorical by default; change if your sensitive attr is numerical)
    t_achieved, _, _ = detect_t_closeness(g, qi_props, sens_prop,
                                          attr_type='categorical', verbose=True)

    print("=" * 60)
    print(f"SUMMARY: achieved k >= {k_achieved}, "
          f"achieved l (distinct) >= {l_achieved if l_type=='distinct' else 'see above'}, "
          f"achieved t <= {t_achieved:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()