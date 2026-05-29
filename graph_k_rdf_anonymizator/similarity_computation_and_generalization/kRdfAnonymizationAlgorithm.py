import copy
from similarity_computation_and_generalization.similarityComputation import *
from similarity_computation_and_generalization.generalization import *
from similarity_computation_and_generalization.buildRDF import *
from similarity_computation_and_generalization.privacyConstraints import (
    compute_global_distributions,
    repair_groups,
    suppress_violating_groups,
)


def k_RDF_Anonymity(fnhc_dict: dict, k: int, attributes: list,
                    unidirectional_connections: list, bidirectional_connections: list,
                    weigths: list, hierarchies: dict, sensitive_attributes: list,
                    l: int = None, t: float = None, c: float = None,
                    l_type: str = 'distinct', attr_types: dict = None):
    """
    Extended k-RDF-Anonymity with optional l-diversity and t-closeness.

    New parameters
    --------------
    l : int
        Minimum l for l-diversity (None = disabled).
    t : float
        Maximum EMD for t-closeness (None = disabled).
    c : float
        Recursive (c,l)-diversity constant (default 1.5).
    l_type : {'distinct', 'entropy', 'recursive'}
        Which l-diversity instantiation to enforce.
    attr_types : dict
        {sensitive_attr: 'numerical'|'categorical'} for t-closeness EMD.
        If None, auto-detected from values.
    """

    # ------------------------------------------------------------------
    # PRE-COMPUTE GLOBAL DISTRIBUTIONS (needed for t-closeness)
    # ------------------------------------------------------------------
    global_dists = {}
    if t is not None and sensitive_attributes:
        global_dists = compute_global_distributions(fnhc_dict, sensitive_attributes)

    all_people = list(fnhc_dict.keys())
    people = all_people.copy()
    groups = []          # PHASE 1: collect raw groups (do not generalize yet)

    # ------------------------------------------------------------------
    # PHASE 1: Greedy grouping (same logic as original)
    # ------------------------------------------------------------------
    print(f"Length of people: {len(people)} | k: {k}")
    while len(people) >= 2 * k:
        # Pick highest-degree node as target
        maximum = 0
        target = None
        for i in people:
            if fnhc_dict[i]["degree"] > maximum:
                maximum = fnhc_dict[i]["degree"]
                target = i

        people.remove(target)

        # Compute similarities to all remaining nodes
        sim_dict = {}
        for u in people:
            sim_list_u = []

            # -- Attribute similarity
            if attributes is not None:
                for attribute in attributes:
                    if (attribute in fnhc_dict[target]) and (attribute in fnhc_dict[u]):
                        sim = sim_attributes(fnhc_dict[target], fnhc_dict[u],
                                            hierarchies[attribute], attribute)
                    else:
                        sim = 1
                    sim_list_u.append(sim)

            # -- Unidirectional connection similarity
            if unidirectional_connections is not None:
                for conn in unidirectional_connections:
                    if (conn in fnhc_dict[target]) and (conn in fnhc_dict[u]):
                        sim = sim_unidirectional_connections(
                            fnhc_dict[target], fnhc_dict[u], conn)
                    elif conn in fnhc_dict[target]:
                        sim = len(fnhc_dict[target][conn])
                    elif conn in fnhc_dict[u]:
                        sim = len(fnhc_dict[u][conn])
                    else:
                        sim = 0
                    sim_list_u.append(sim)

            # -- Bidirectional connection similarity
            if bidirectional_connections is not None:
                for conn in bidirectional_connections:
                    t_has = len(fnhc_dict[target].get(conn, [])) > 0
                    u_has = len(fnhc_dict[u].get(conn, [])) > 0
                    if t_has and u_has:
                        code_key = "full_code_%s" % conn
                        ct = copy.deepcopy(fnhc_dict[target].get(code_key, []))
                        cu = copy.deepcopy(fnhc_dict[u].get(code_key, []))
                        sim = sim_bidirectional_connections(ct, cu,
                                                            complete_similarity=False)
                    elif t_has:
                        sim = len(fnhc_dict[target][conn])
                    elif u_has:
                        sim = len(fnhc_dict[u][conn])
                    else:
                        sim = 0
                    sim_list_u.append(sim)

            sim_dict[u] = similarityComputation(weigths, sim_list_u)

        # Select k-1 most similar nodes
        best_fitting_vertices = []
        for _ in range(k - 1):
            if not sim_dict:
                break
            u = min(sim_dict, key=sim_dict.get)
            best_fitting_vertices.append(u)
            del sim_dict[u]

        neighborhood = best_fitting_vertices.copy()
        neighborhood.append(target)
        groups.append(neighborhood)

        for vertex in best_fitting_vertices:
            if vertex in people:
                print(f"Removing vertex {vertex} from people...")
                people.remove(vertex)

    # ------------------------------------------------------------------
    # Remainder group (everyone left over)
    # ------------------------------------------------------------------
    if people:
        groups.append(people.copy())

    # ------------------------------------------------------------------
    # PHASE 2: Repair groups for l-diversity / t-closeness
    # ------------------------------------------------------------------
    if l is not None or t is not None:
        groups = repair_groups(
            groups, fnhc_dict, k, l, t, c, sensitive_attributes,
            global_dists, weigths, hierarchies, attributes,
            unidirectional_connections, bidirectional_connections,
            l_type=l_type
        )

        # Final fallback: suppress any groups that still violate
        fnhc_dict = suppress_violating_groups(
            groups, fnhc_dict, sensitive_attributes, l, t, global_dists, l_type
        )

    # ------------------------------------------------------------------
    # PHASE 3: Generalize all groups at once
    # ------------------------------------------------------------------
    for group in groups:
        if attributes is not None:
            for attribute in attributes:
                fnhc_dict = generalize_attribute(group, fnhc_dict,
                                                hierarchies[attribute], attribute)

        if unidirectional_connections is not None:
            for conn in unidirectional_connections:
                fnhc_dict = generalize_unidirectional_connection(
                    group, fnhc_dict, conn)

        if bidirectional_connections is not None:
            for conn in bidirectional_connections:
                # 'all_people' used as the pool for edge anonymization
                fnhc_dict = generalize_biderctional_connections(
                    group, fnhc_dict, all_people, conn)

    # ------------------------------------------------------------------
    # BUILD RDF
    # ------------------------------------------------------------------
    g_anonymized = build_rdf(fnhc_dict, attributes, unidirectional_connections,
                            bidirectional_connections, sensitive_attributes)
    return g_anonymized