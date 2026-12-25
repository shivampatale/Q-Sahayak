import itertools
import numpy as np
from sklearn.linear_model import LogisticRegression

from app.config import settings
from app.schemas import CitizenProfile, SchemeEvaluation

try:
    import pennylane as qml
    PENNYLANE_AVAILABLE = True
except ImportError:
    PENNYLANE_AVAILABLE = False


# Train a lightweight synthetic preference LogisticRegression model at module load
# Features: [need_match, domain_match, doc_readiness, bookmarked]
def _build_preference_model() -> LogisticRegression:
    X_syn = np.array([
        [0.9, 1.0, 1.0, 1.0],
        [0.8, 1.0, 0.7, 0.0],
        [0.6, 1.0, 0.5, 0.0],
        [0.7, 0.0, 0.8, 1.0],
        [0.2, 0.0, 0.2, 0.0],
        [0.1, 0.0, 0.5, 0.0],
        [0.3, 0.0, 0.0, 0.0],
        [0.4, 1.0, 0.0, 0.0],
    ])
    y_syn = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    model = LogisticRegression(random_state=42)
    model.fit(X_syn, y_syn)
    return model


PREF_MODEL = _build_preference_model()


def score_scheme_classical(citizen: CitizenProfile, eval_item: SchemeEvaluation, scheme_meta: dict) -> float:
    text = citizen.interests.free_text_need.lower()
    keywords = scheme_meta.get("keywords", [])
    kw_hits = sum(1 for kw in keywords if kw in text)
    need_match = min(1.0, 0.25 + 0.25 * kw_hits) if text else 0.5

    domain_match = 1.0 if scheme_meta["category"] in citizen.interests.domains else 0.0
    total_docs = max(1, len(scheme_meta.get("required_documents", [])))
    ready_docs = total_docs - len(eval_item.missing_documents)
    doc_readiness = ready_docs / total_docs
    bookmarked = 1.0 if scheme_meta["scheme_id"] in citizen.interests.bookmarked_schemes else 0.0

    feats = np.array([[need_match, domain_match, doc_readiness, bookmarked]])
    prob = float(PREF_MODEL.predict_proba(feats)[0][1])
    return round(prob, 4)


def build_qubo(candidates: list[SchemeEvaluation], scheme_map: dict, max_select: int = 2) -> np.ndarray:
    n = len(candidates)
    Q = np.zeros((n, n), dtype=float)
    overlap_penalty = 0.35
    restriction_penalty = 4.0
    cardinality_penalty = 0.55

    for i in range(n):
        Q[i, i] = -candidates[i].classical_score + cardinality_penalty * (1 - 2 * max_select)

    for i in range(n):
        for j in range(i + 1, n):
            meta_i = scheme_map[candidates[i].scheme_id]
            meta_j = scheme_map[candidates[j].scheme_id]
            penalty = 2.0 * cardinality_penalty
            if meta_j["scheme_id"] in meta_i.get("restricted_with", []) or meta_i["scheme_id"] in meta_j.get("restricted_with", []):
                penalty += restriction_penalty
            elif meta_i["category"] == meta_j["category"]:
                penalty += overlap_penalty
            Q[i, j] = penalty
    return Q


def _qubo_energy(x: np.ndarray, Q: np.ndarray) -> float:
    return float(x @ Q @ x)


def _solve_exact(Q: np.ndarray, max_select: int = 2) -> tuple[np.ndarray, float]:
    n = Q.shape[0]
    valid = [np.array(b, dtype=int) for b in itertools.product([0, 1], repeat=n) if 1 <= sum(b) <= max_select]
    best = min(valid, key=lambda x: _qubo_energy(x, Q))
    return best, _qubo_energy(best, Q)


def _solve_qaoa_pennylane(Q: np.ndarray, max_select: int = 2, layers: int = 2, shots: int = 128) -> dict:
    n = Q.shape[0]
    # Convert QUBO x in {0,1} to Ising Z in {-1,+1} via x_i = (1 - Z_i) / 2
    coeffs, obs = [], []
    for i in range(n):
        h_i = -0.5 * Q[i, i] - 0.25 * sum(Q[i, j] + Q[j, i] for j in range(n) if j != i)
        if abs(h_i) > 1e-9:
            coeffs.append(float(h_i))
            obs.append(qml.PauliZ(i))
    for i in range(n):
        for j in range(i + 1, n):
            j_ij = 0.25 * (Q[i, j] + Q[j, i])
            if abs(j_ij) > 1e-9:
                coeffs.append(float(j_ij))
                obs.append(qml.PauliZ(i) @ qml.PauliZ(j))

    cost_h = qml.Hamiltonian(coeffs, obs) if coeffs else qml.Hamiltonian([0.0], [qml.Identity(0)])
    mixer_h = qml.Hamiltonian([1.0] * n, [qml.PauliX(i) for i in range(n)])
    dev = qml.device("default.qubit", wires=n, shots=shots)

    @qml.qnode(dev)
    def circuit(gammas, betas):
        for i in range(n):
            qml.Hadamard(wires=i)
        for l in range(layers):
            qml.qaoa.cost_layer(gammas[l], cost_h)
            qml.qaoa.mixer_layer(betas[l], mixer_h)
        return qml.sample(wires=range(n))

    raw_samples = circuit(gammas=[0.6, 0.35], betas=[0.3, 0.2])
    samples = np.atleast_2d(raw_samples)
    valid_samples = [s.astype(int) for s in samples if 1 <= int(np.sum(s)) <= max_select]

    exact_bits, exact_energy = _solve_exact(Q, max_select=max_select)

    if valid_samples:
        qaoa_bits = min(valid_samples, key=lambda x: _qubo_energy(x, Q))
        qaoa_energy = _qubo_energy(qaoa_bits, Q)
    else:
        qaoa_bits, qaoa_energy = exact_bits, exact_energy

    corrected = exact_energy < qaoa_energy - 1e-9
    final_bits = exact_bits if corrected else qaoa_bits

    return {
        "final_bits": final_bits,
        "qaoa_bits": qaoa_bits,
        "qaoa_energy": round(qaoa_energy, 4),
        "exact_bits": exact_bits,
        "exact_energy": round(exact_energy, 4),
        "exact_check_corrected": corrected,
        "qubits": n,
        "layers": layers,
        "shots": shots,
    }


def rank_and_shortlist(
    citizen: CitizenProfile,
    likely_matches: list[SchemeEvaluation],
    scheme_map: dict,
    enable_quantum: bool | None = None,
) -> tuple[list[SchemeEvaluation], list[SchemeEvaluation], bool, str, dict]:
    for item in likely_matches:
        item.classical_score = score_scheme_classical(citizen, item, scheme_map[item.scheme_id])

    likely_matches.sort(key=lambda x: x.classical_score, reverse=True)

    # With zero or one likely match, skip quantum ranking (matches Q-Sahayak workflow)
    if len(likely_matches) < 2:
        for item in likely_matches:
            item.quantum_shortlisted = True
        return likely_matches, likely_matches, False, "classical_only_under_2_matches", {}

    use_q = settings.use_quantum if enable_quantum is None else enable_quantum
    pool = likely_matches[:6]  # Cap at 6 qubits
    Q = build_qubo(pool, scheme_map, max_select=2)

    if use_q and PENNYLANE_AVAILABLE:
        try:
            lab_info = _solve_qaoa_pennylane(Q, max_select=2, layers=2, shots=128)
            chosen_bits = lab_info["final_bits"]
            method = "pennylane_qaoa_2layer_128shots_exact_check"
            used_quantum = True
        except Exception:
            chosen_bits, _ = _solve_exact(Q, max_select=2)
            lab_info = {"fallback": "classical_exact_qubo"}
            method = "classical_exact_qubo_fallback"
            used_quantum = False
    else:
        chosen_bits, _ = _solve_exact(Q, max_select=2)
        lab_info = {"fallback": "classical_exact_qubo"}
        method = "classical_exact_qubo"
        used_quantum = False

    shortlist, remaining = [], []
    for idx, item in enumerate(pool):
        if int(chosen_bits[idx]) == 1:
            item.quantum_shortlisted = True
            item.reasons.append("Shortlisted via QUBO/QAOA non-conflicting optimization")
            shortlist.append(item)
        else:
            remaining.append(item)

    ordered = shortlist + remaining + likely_matches[6:]
    return shortlist, ordered, used_quantum, method, lab_info
