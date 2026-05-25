import math
from collections import Counter
import copy

# ============================================================================
# L-DIVERSITY CHECKERS
# ============================================================================

def check_distinct_l_diversity(group, fnhc_dict, sensitive_attributes, l):
    """
    Distinct l-diversity: each group must contain >= l distinct sensitive values.
    Returns (pass: bool, violating_attr: str|None).
    """
    if not sensitive_attributes or l is None or l <= 1:
        return True, None

    for attr in sensitive_attributes:
        values = set()
        for person in group:
            if attr in fnhc_dict[person]:
                val = fnhc_dict[person][attr]
                if isinstance(val, (list, tuple, set)):
                    values.update(str(v) for v in val if v is not None)
                elif val is not None:
                    values.add(str(val))
        if len(values) < l:
            return False, attr
    return True, None


def check_entropy_l_diversity(group, fnhc_dict, sensitive_attributes, l):
    """
    Entropy l-diversity: H(S) >= log(l).
    Returns (pass: bool, violating_attr: str|None, actual_entropy: float).
    """
    if not sensitive_attributes or l is None or l <= 1:
        return True, None, 0.0

    threshold = math.log(l)
    for attr in sensitive_attributes:
        values = []
        for person in group:
            if attr in fnhc_dict[person]:
                val = fnhc_dict[person][attr]
                if isinstance(val, (list, tuple, set)):
                    values.extend(str(v) for v in val if v is not None)
                elif val is not None:
                    values.append(str(val))

        if not values:
            continue

        counts = Counter(values)
        total = len(values)
        entropy = -sum((c / total) * math.log(c / total) for c in counts.values())
        if entropy < threshold:
            return False, attr, entropy
    return True, None, 0.0


def check_recursive_l_diversity(group, fnhc_dict, sensitive_attributes, c, l):
    """
    Recursive (c,l)-diversity: r_1 < c * sum(r_l ... r_m).
    Returns (pass: bool, violating_attr: str|None).
    """
    if not sensitive_attributes or l is None or c is None:
        return True, None

    for attr in sensitive_attributes:
        values = []
        for person in group:
            if attr in fnhc_dict[person]:
                val = fnhc_dict[person][attr]
                if isinstance(val, (list, tuple, set)):
                    values.extend(str(v) for v in val if v is not None)
                elif val is not None:
                    values.append(str(val))

        if not values:
            continue

        counts = sorted(Counter(values).values(), reverse=True)
        if len(counts) < l:
            return False, attr

        r1 = counts[0]
        tail = sum(counts[l - 1:])
        if tail == 0 or r1 >= c * tail:
            return False, attr
    return True, None


# ============================================================================
# T-CLOSENESS: EMD HELPERS
# ============================================================================

def compute_emd_numerical(group_dist, global_dist):
    """
    EMD for numerical attributes using L1 ground distance.
    For 1D ordered domains, EMD = integral of |CDF_group - CDF_global|.
    """
    all_vals = sorted(set(group_dist.keys()) | set(global_dist.keys()))
    cdf_g = 0.0
    cdf_gl = 0.0
    emd = 0.0
    for v in all_vals:
        cdf_g += group_dist.get(v, 0.0)
        cdf_gl += global_dist.get(v, 0.0)
        emd += abs(cdf_g - cdf_gl)
    return emd


def compute_emd_categorical(group_dist, global_dist):
    """
    EMD for categorical attributes without a domain metric.
    Uses total variation distance (equivalent to EMD when ground distance = 1).
    NOTE: For true t-closeness with categorical hierarchies, replace this
    with a hierarchy-aware ground distance.
    """
    cats = set(group_dist.keys()) | set(global_dist.keys())
    return 0.5 * sum(abs(group_dist.get(c, 0.0) - global_dist.get(c, 0.0)) for c in cats)


def build_distribution(group, fnhc_dict, attr):
    """Build {value: probability} for a sensitive attribute inside a group."""
    values = []
    for person in group:
        if attr in fnhc_dict[person]:
            val = fnhc_dict[person][attr]
            if isinstance(val, (list, tuple, set)):
                values.extend(str(v) for v in val if v is not None)
            elif val is not None:
                values.append(str(val))

    if not values:
        return {}
    counts = Counter(values)
    total = len(values)
    return {k: v / total for k, v in counts.items()}


def compute_global_distributions(fnhc_dict, sensitive_attributes):
    """Pre-compute global distributions for t-closeness."""
    dists = {}
    for attr in sensitive_attributes:
        dists[attr] = build_distribution(list(fnhc_dict.keys()), fnhc_dict, attr)
    return dists


def check_t_closeness(group, fnhc_dict, sensitive_attributes, global_dists, t,
                      attr_types=None):
    """
    Check t-closeness for all sensitive attributes.
    attr_types: dict {attr: 'numerical'|'categorical'}. If None, auto-infers.
    Returns (pass: bool, violating_attr: str|None, emd: float).
    """
    if not sensitive_attributes or t is None or not global_dists:
        return True, None, 0.0

    for attr in sensitive_attributes:
        g_dist = build_distribution(group, fnhc_dict, attr)
        if not g_dist:
            continue
        gl_dist = global_dists.get(attr, {})
        if not gl_dist:
            continue

        # Infer type if not provided
        atype = 'categorical'
        if attr_types and attr in attr_types:
            atype = attr_types[attr]
        else:
            try:
                [float(k) for k in list(g_dist.keys())[:3]]
                atype = 'numerical'
            except (ValueError, TypeError):
                atype = 'categorical'

        if atype == 'numerical':
            g_d = {float(k): v for k, v in g_dist.items()}
            gl_d = {float(k): v for k, v in gl_dist.items()}
            emd = compute_emd_numerical(g_d, gl_d)
        else:
            emd = compute_emd_categorical(g_dist, gl_dist)

        if emd > t:
            return False, attr, emd
    return True, None, 0.0


# ============================================================================
# GROUP REPAIR & MERGE LOGIC
# ============================================================================

def compute_group_similarity(group_a, group_b, fnhc_dict, attributes,
                             unidirectional_connections, bidirectional_connections,
                             weights, hierarchies):
    """
    Compute dissimilarity between two groups (lower = more similar).
    Samples up to 3 representatives from each group for efficiency.
    """
    if not group_a or not group_b:
        return float('inf')

    reps_a = group_a[:min(3, len(group_a))]
    reps_b = group_b[:min(3, len(group_b))]
    total_sim = 0.0
    count = 0

    for target in reps_a:
        for u in reps_b:
            sim_list = []

            if attributes:
                for attr in attributes:
                    if (attr in fnhc_dict[target]) and (attr in fnhc_dict[u]):
                        sim = sim_attributes(fnhc_dict[target], fnhc_dict[u],
                                             hierarchies.get(attr, {}), attr)
                    else:
                        sim = 1
                    sim_list.append(sim)

            if unidirectional_connections:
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
                    sim_list.append(sim)

            if bidirectional_connections:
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
                    sim_list.append(sim)

            total_sim += similarityComputation(weights, sim_list)
            count += 1

    return total_sim / count if count > 0 else float('inf')


def repair_groups(groups, fnhc_dict, k, l, t, c, sensitive_attributes,
                  global_dists, weights, hierarchies, attributes,
                  unidirectional_connections, bidirectional_connections,
                  l_type='distinct'):
    """
    Iteratively merge violating groups with their most similar neighbor
    until all groups satisfy l-diversity and t-closeness (or no merges left).
    """
    if not sensitive_attributes or (l is None and t is None):
        return groups

    max_iter = len(groups) * 3
    for _ in range(max_iter):
        changed = False
        i = 0
        while i < len(groups):
            group = groups[i]
            if len(group) < k:
                i += 1
                continue

            # Check l-diversity
            l_ok = True
            if l is not None and l > 1:
                if l_type == 'distinct':
                    l_ok, _ = check_distinct_l_diversity(
                        group, fnhc_dict, sensitive_attributes, l)
                elif l_type == 'entropy':
                    l_ok, _, _ = check_entropy_l_diversity(
                        group, fnhc_dict, sensitive_attributes, l)
                elif l_type == 'recursive':
                    l_ok, _ = check_recursive_l_diversity(
                        group, fnhc_dict, sensitive_attributes, c or 1.5, l)

            # Check t-closeness
            t_ok = True
            if t is not None and global_dists:
                t_ok, _, _ = check_t_closeness(
                    group, fnhc_dict, sensitive_attributes, global_dists, t)

            if l_ok and t_ok:
                i += 1
                continue

            # Find most similar group to merge with
            best_j = None
            best_sim = float('inf')
            for j in range(len(groups)):
                if j == i:
                    continue
                sim = compute_group_similarity(
                    group, groups[j], fnhc_dict, attributes,
                    unidirectional_connections, bidirectional_connections,
                    weights, hierarchies)
                if sim < best_sim:
                    best_sim = sim
                    best_j = j

            if best_j is not None:
                groups[best_j].extend(group)
                groups.pop(i)
                changed = True
                # Restart scan since indices changed
                break
            else:
                i += 1

        if not changed:
            break

    return groups


def suppress_violating_groups(groups, fnhc_dict, sensitive_attributes,
                              l, t, global_dists, l_type='distinct'):
    """
    Final fallback: replace sensitive values with '**SUPPRESSED**' in any
    group that still violates constraints after all possible merges.
    """
    if not sensitive_attributes:
        return fnhc_dict

    for group in groups:
        l_ok = True
        if l is not None and l > 1:
            if l_type == 'distinct':
                l_ok, _ = check_distinct_l_diversity(
                    group, fnhc_dict, sensitive_attributes, l)
            elif l_type == 'entropy':
                l_ok, _, _ = check_entropy_l_diversity(
                    group, fnhc_dict, sensitive_attributes, l)
            elif l_type == 'recursive':
                l_ok, _ = check_recursive_l_diversity(
                    group, fnhc_dict, sensitive_attributes, 1.5, l)

        t_ok = True
        if t is not None and global_dists:
            t_ok, _, _ = check_t_closeness(
                group, fnhc_dict, sensitive_attributes, global_dists, t)

        if not l_ok or not t_ok:
            for person in group:
                for attr in sensitive_attributes:
                    if attr in fnhc_dict[person]:
                        fnhc_dict[person][attr] = "**SUPPRESSED**"
    return fnhc_dict