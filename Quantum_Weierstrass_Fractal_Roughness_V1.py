# Quantum_Weierstrass_Fractal_Roughness 



# =============================================================================
# Quantum_Weierstrass_Fractal_Roughness_V1.py
# =============================================================================
#
# Quantum Weierstrass Fractal Roughness V1
#
# Lacunary Harmonic Series
# Multiscale Finite Differences
# Complex Quantum Amplitudes
# Learned Relative Phases
# Coherent Roughness Interference
# Collective Seven-Number Dispersion
# Exact Moment Normalization
# Exhaustive Global MAP
#
# Python 3.11
# Qiskit 1.4.4
# Apple Silicon M1 Pro | 16 GB RAM
#
# =============================================================================


import math
import random
import re

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator, Statevector


random.seed(39)
np.random.seed(39)


# =============================================================================
# CSV
# =============================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_2994.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4744_k103_loto_plus_1750.csv"),
)



# =============================================================================
# CONFIGURATION
# =============================================================================

N_NUMBERS = 39
DRAW_SIZE = 7

N_HARMONICS = 8
N_SCALES = 2

TOTAL_QUBITS = 4
HILBERT_DIM = 16

SHORT_LAG = 1
LONG_LAG = 9

MAX_CONSECUTIVE = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_HISTORY = 150

BATCH_SIZE = 256

DETAILS = False

EPS = 1.0e-14

EXPECTED_COMBINATIONS = math.comb(
    N_NUMBERS,
    DRAW_SIZE,
)

NUMBER_INDICES = np.arange(
    N_NUMBERS,
    dtype=np.int64,
)


# =============================================================================
# WEIERSTRASS PARAMETERS
# =============================================================================
#
# W(x) = sum_n a^n cos(pi*b^n*x)
#
# Koristi se konačna aproksimacija sa osam harmonika.
#
# Kompleksni oblik:
#
# W_complex(x) = sum_n a^n exp(i*pi*b^n*x)
#
# Realni deo reprodukuje odgovarajući kosinusni zbir.
#
# =============================================================================

WEIERSTRASS_A = (
    0.55,
    0.70,
    0.85,
)

WEIERSTRASS_B = (
    3,
    5,
)

TEMPORAL_DECAYS = (
    0.80,
    0.93,
)

QUANTUM_STRENGTHS = (
    -0.80,
    -0.40,
    -0.20,
    -0.10,
    -0.05,
    0.05,
    0.10,
    0.20,
    0.40,
    0.80,
)

DISPERSION_COUPLINGS = (
    -0.75,
    -0.35,
    -0.10,
    0.10,
    0.35,
    0.75,
    1.50,
)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass(frozen=True)
class Parameters:

    a: float
    b: int
    decay: float
    quantum_strength: float
    dispersion_coupling: float


@dataclass
class QuantumModel:

    phases: np.ndarray
    coherence: np.ndarray
    circuit: QuantumCircuit
    operator: np.ndarray
    transitions: int


@dataclass
class Result:

    filename: str
    validation_nll: float
    test_nll: float
    next_numbers: tuple
    parameters: Parameters
    next_scores: np.ndarray
    next_weights: np.ndarray
    next_amplitudes: np.ndarray
    quantum_phases: np.ndarray
    next_dispersion: float
    next_log_probability: float
    unconstrained_next: tuple
    history: np.ndarray


# =============================================================================
# NUMERICAL SAFETY
# =============================================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def check_finite(array, name):

    require(
        np.all(np.isfinite(array)),
        f"{name}: neispravne numericke vrednosti.",
    )


def check_unitary(matrix, name):

    identity = np.eye(
        matrix.shape[0],
        dtype=np.complex128,
    )

    error = float(
        np.max(
            np.abs(
                matrix.conj().T @ matrix
                - identity
            )
        )
    )

    require(
        np.isfinite(error)
        and error < 1.0e-9,
        f"{name}: greska unitarnosti {error}",
    )


# =============================================================================
# CSV READER
# =============================================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
    ) as stream:

        for line_number, line in enumerate(
            stream,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            line = line.replace('"', "")

            fields = [
                field
                for field in re.split(
                    r"[,;\s]+",
                    line,
                )
                if field
            ]

            if len(fields) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"pronadjeno {len(fields)} brojeva."
                )

            try:

                numbers = tuple(
                    int(field)
                    for field in fields
                )

            except ValueError as error:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravan numericki podatak."
                ) from error

            if len(set(numbers)) != DRAW_SIZE:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljeni brojevi."
                )

            if min(numbers) < 1 or max(numbers) > N_NUMBERS:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "brojevi moraju biti od 1 do 39."
                )

            rows.append(
                tuple(sorted(numbers))
            )

    draws = np.asarray(
        rows,
        dtype=np.int64,
    )

    require(
        len(draws) >= MIN_HISTORY,
        f"{path.name}: nedovoljna istorija.",
    )

    require(
        draws.shape == (len(draws), DRAW_SIZE),
        f"{path.name}: neispravan oblik CSV podataka.",
    )

    return draws


def encode_draws(draws):

    occupation = np.zeros(
        (len(draws), N_NUMBERS),
        dtype=np.float64,
    )

    occupation[
        np.arange(len(draws))[:, None],
        draws - 1,
    ] = 1.0

    require(
        np.all(
            occupation.sum(axis=1) == DRAW_SIZE
        ),
        "Neispravno kodiranje kombinacija.",
    )

    return occupation


# =============================================================================
# CAUSAL TEMPORAL SIGNAL
# =============================================================================
#
# Za svaki pojedinačni broj konstruiše se vremenski signal:
#
# x_t = decay*x_(t-1) + (1-decay)*X_t
#
# X_t pripada skupu {0,1}.
#
# Početna normalizacija uklanja uticaj prazne memorije.
#
# Signal služi kao argument Weierstrassove funkcije.
# Ne koristi se kao direktna rang-lista brojeva.
#
# =============================================================================

def temporal_signal(
    occupation,
    decay,
):

    require(
        0.0 < decay < 1.0,
        "Neispravan vremenski faktor.",
    )

    n, size = occupation.shape

    signal = np.empty(
        (n, size),
        dtype=np.float64,
    )

    memory = np.zeros(
        size,
        dtype=np.float64,
    )

    normalization = 0.0

    for t in range(n):

        memory = (
            decay * memory
            + (1.0 - decay) * occupation[t]
        )

        normalization = (
            decay * normalization
            + (1.0 - decay)
        )

        signal[t] = (
            memory / normalization
        )

    require(
        np.min(signal) >= -1.0e-10
        and np.max(signal) <= 1.0 + 1.0e-10,
        "Vremenski signal je izvan opsega.",
    )

    check_finite(
        signal,
        "Temporal signal",
    )

    return signal


# =============================================================================
# WEIERSTRASS HARMONIC BASIS
# =============================================================================

def harmonic_parameters(a, b):

    require(
        0.0 < a < 1.0,
        "Parametar a mora biti izmedju 0 i 1.",
    )

    require(
        b >= 3 and b % 2 == 1,
        "Parametar b mora biti neparan ceo broj.",
    )

    levels = np.arange(
        N_HARMONICS,
        dtype=np.float64,
    )

    amplitudes = np.power(
        a,
        levels,
    )

    frequencies = (
        math.pi
        * np.power(
            float(b),
            levels,
        )
    )

    return (
        amplitudes,
        frequencies,
    )


def complex_harmonics(
    values,
    amplitudes,
    frequencies,
):

    arguments = (
        values[..., None]
        * frequencies
    )

    return (
        amplitudes
        * np.exp(
            1j * arguments
        )
    )


# =============================================================================
# FRACTAL ROUGHNESS ENCODING
# =============================================================================
#
# Za svaki harmonik:
#
# D_n(t,h) =
# a^n * [
#     exp(i*pi*b^n*x_t)
#     - exp(i*pi*b^n*x_(t-h))
# ]
#
# Kratka skala h=1.
# Duga skala h=9.
#
# Amplitude sadrže promenu kompleksnog harmonika.
#
# Dodatni referentni član predstavlja trenutno
# Weierstrassovo stanje i sprečava gubitak informacije
# o apsolutnoj veličini promena pri normalizaciji.
#
# =============================================================================

def build_quantum_amplitudes(
    signal,
    a,
    b,
):

    n, size = signal.shape

    harmonic_amplitudes, frequencies = (
        harmonic_parameters(
            a,
            b,
        )
    )

    result = np.empty(
        (
            n,
            size,
            HILBERT_DIM,
        ),
        dtype=np.complex128,
    )

    for start in range(
        0,
        n,
        BATCH_SIZE,
    ):

        end = min(
            start + BATCH_SIZE,
            n,
        )

        times = np.arange(
            start,
            end,
            dtype=np.int64,
        )

        short_indices = np.maximum(
            times - SHORT_LAG,
            0,
        )

        long_indices = np.maximum(
            times - LONG_LAG,
            0,
        )

        current = complex_harmonics(
            signal[times],
            harmonic_amplitudes,
            frequencies,
        )

        previous_short = complex_harmonics(
            signal[short_indices],
            harmonic_amplitudes,
            frequencies,
        )

        previous_long = complex_harmonics(
            signal[long_indices],
            harmonic_amplitudes,
            frequencies,
        )

        short_difference = (
            current - previous_short
        )

        long_difference = (
            current - previous_long
        )

        available_long = np.maximum(
            times - long_indices,
            1,
        ).astype(np.float64)

        long_difference /= np.sqrt(
            available_long
        )[:, None, None]

        # Referentna amplituda je deterministička
        # i zavisi od trenutnog istorijskog signala.

        reference = (
            0.25 * current
        )

        short_channel = (
            reference + short_difference
        )

        long_channel = (
            reference + long_difference
        )

        states = np.concatenate(
            (
                short_channel,
                long_channel,
            ),
            axis=2,
        )

        norms = np.sqrt(
            np.sum(
                np.abs(states) ** 2,
                axis=2,
                keepdims=True,
            )
        )

        require(
            np.all(norms > EPS),
            "Nulta norma Weierstrassovog stanja.",
        )

        states /= norms

        result[
            start:end
        ] = states

    check_finite(
        result,
        "Weierstrass quantum amplitudes",
    )

    require(
        np.allclose(
            np.sum(
                np.abs(result) ** 2,
                axis=2,
            ),
            1.0,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Weierstrassove amplitude nisu normalizovane.",
    )

    return result


# =============================================================================
# HISTORICAL QUANTUM PHASE LEARNING
# =============================================================================
#
# Za svaki harmonik određuje se kompleksna koherencija:
#
# C_n = conjugate(short_n) * long_n
#
# Posebno se akumuliraju stanja koja su prethodila
# pojavljivanju i nepojavljivanju broja.
#
# Delta_n = E[C_n | hit] - E[C_n | miss]
#
# Faza -arg(Delta_n) usklađuje prediktivnu koherenciju.
#
# =============================================================================

def learn_relative_phases(
    amplitudes,
    occupation,
    history_end,
):

    require(
        2 <= history_end <= len(occupation),
        "Neispravna granica ucenja.",
    )

    hit_sum = np.zeros(
        N_HARMONICS,
        dtype=np.complex128,
    )

    miss_sum = np.zeros_like(
        hit_sum
    )

    hit_count = 0.0
    miss_count = 0.0

    transitions = history_end - 1

    for start in range(
        0,
        transitions,
        BATCH_SIZE,
    ):

        end = min(
            start + BATCH_SIZE,
            transitions,
        )

        states = amplitudes[
            start:end
        ]

        targets = occupation[
            start + 1:
            end + 1
        ]

        short = states[
            :,
            :,
            :N_HARMONICS,
        ]

        long = states[
            :,
            :,
            N_HARMONICS:,
        ]

        coherence = (
            np.conjugate(short) * long
        )

        hit_sum += np.einsum(
            "tih,ti->h",
            coherence,
            targets,
            optimize=True,
        )

        miss_sum += np.einsum(
            "tih,ti->h",
            coherence,
            1.0 - targets,
            optimize=True,
        )

        hit_count += float(
            targets.sum()
        )

        miss_count += float(
            (1.0 - targets).sum()
        )

    require(
        hit_count > 0.0
        and miss_count > 0.0,
        "Prazna istorijska kvantna memorija.",
    )

    require(
        int(hit_count)
        == transitions * DRAW_SIZE,
        "Nisu obradjeni svi pozitivni prelazi.",
    )

    require(
        int(miss_count)
        == transitions * (N_NUMBERS - DRAW_SIZE),
        "Nisu obradjeni svi negativni prelazi.",
    )

    hit_coherence = (
        hit_sum / hit_count
    )

    miss_coherence = (
        miss_sum / miss_count
    )

    difference = (
        hit_coherence
        - miss_coherence
    )

    check_finite(
        difference,
        "Learned quantum coherences",
    )

    phases = -np.angle(
        difference
    )

    phases[
        np.abs(difference) < EPS
    ] = 0.0

    return (
        phases,
        difference,
    )


# =============================================================================
# QISKIT WEIERSTRASS CIRCUIT
# =============================================================================
#
# q0, q1, q2 = osam harmonika
# q3         = vremenska skala
#
# 1. Naučeni fazni operator.
# 2. Interferencija kratke i duge skale.
# 3. Interferencija osam harmonika.
#
# =============================================================================

def build_quantum_circuit(phases):

    require(
        phases.shape == (N_HARMONICS,),
        "Neispravan broj kvantnih faza.",
    )

    circuit = QuantumCircuit(
        TOTAL_QUBITS
    )

    diagonal = np.ones(
        HILBERT_DIM,
        dtype=np.complex128,
    )

    diagonal[
        N_HARMONICS:
    ] = np.exp(
        1j * phases
    )

    phase_operator = np.diag(
        diagonal
    )

    check_unitary(
        phase_operator,
        "Weierstrass phase operator",
    )

    circuit.append(
        UnitaryGate(
            phase_operator,
            label="RoughnessPhase",
        ),
        [0, 1, 2, 3],
    )

    # Interferencija vremenskih skala.

    circuit.h(3)

    # Koherentna interferencija harmonika.

    circuit.h(0)
    circuit.h(1)
    circuit.h(2)

    return circuit


def fit_quantum_model(
    amplitudes,
    occupation,
    history_end,
):

    phases, coherence = learn_relative_phases(
        amplitudes,
        occupation,
        history_end,
    )

    circuit = build_quantum_circuit(
        phases
    )

    operator = np.asarray(
        Operator(circuit).data,
        dtype=np.complex128,
    )

    check_unitary(
        operator,
        "Qiskit Weierstrass operator",
    )

    return QuantumModel(
        phases=phases,
        coherence=coherence,
        circuit=circuit,
        operator=operator,
        transitions=history_end - 1,
    )


# =============================================================================
# QUANTUM MEASUREMENT
# =============================================================================
#
# Kanal q3=0 predstavlja konstruktivnu interferenciju.
# Kanal q3=1 predstavlja destruktivnu interferenciju.
#
# Poseban doprinos imaju koherentni harmonijski modovi
# 000 i 1000.
#
# Q_i pripada intervalu [-1,1].
#
# =============================================================================

def scores_from_born(probabilities):

    require(
        probabilities.shape[-1]
        == HILBERT_DIM,
        "Neispravna dimenzija Bornove raspodele.",
    )

    constructive = probabilities[
        ...,
        :N_HARMONICS,
    ].sum(axis=-1)

    destructive = probabilities[
        ...,
        N_HARMONICS:,
    ].sum(axis=-1)

    coherent_mode = (
        probabilities[..., 0]
        - probabilities[..., N_HARMONICS]
    )

    collective = (
        constructive - destructive
    )

    scores = (
        0.50 * collective
        + 0.50 * coherent_mode
    )

    require(
        np.all(scores >= -1.0 - 1.0e-9)
        and np.all(scores <= 1.0 + 1.0e-9),
        "Kvantni skor je izvan opsega.",
    )

    return scores


def quantum_scores_batch(
    amplitudes,
    model,
):

    shape = amplitudes.shape[:-1]

    flat = amplitudes.reshape(
        -1,
        HILBERT_DIM,
    )

    # Vektorizovana primena operatora dobijenog
    # iz stvarnog Qiskit prediktivnog kola.

    evolved = (
        flat @ model.operator.T
    )

    probabilities = np.abs(
        evolved
    ) ** 2

    totals = probabilities.sum(
        axis=1,
        keepdims=True,
    )

    require(
        np.allclose(
            totals,
            1.0,
            atol=1.0e-9,
            rtol=1.0e-9,
        ),
        "Qiskit evolucija nije normalizovana.",
    )

    probabilities /= totals

    scores = scores_from_born(
        probabilities
    )

    check_finite(
        scores,
        "Quantum roughness scores",
    )

    return scores.reshape(
        shape
    )


# =============================================================================
# DIRECT QISKIT NEXT
# =============================================================================

def direct_qiskit_next(
    amplitudes,
    model,
):

    require(
        amplitudes.shape
        == (N_NUMBERS, HILBERT_DIM),
        "Neispravan oblik NEXT amplituda.",
    )

    scores = np.empty(
        N_NUMBERS,
        dtype=np.float64,
    )

    evolved_states = np.empty(
        (
            N_NUMBERS,
            HILBERT_DIM,
        ),
        dtype=np.complex128,
    )

    for number in range(N_NUMBERS):

        initial = Statevector(
            amplitudes[number]
        )

        evolved = initial.evolve(
            model.circuit
        )

        state = np.asarray(
            evolved.data,
            dtype=np.complex128,
        )

        probabilities = np.abs(
            state
        ) ** 2

        total = float(
            probabilities.sum()
        )

        require(
            abs(total - 1.0) < 1.0e-9,
            "NEXT Statevector nije normalizovan.",
        )

        probabilities /= total

        scores[number] = float(
            scores_from_born(
                probabilities
            )
        )

        evolved_states[number] = state

    return scores, evolved_states


# =============================================================================
# JOINT FRACTAL DISTRIBUTION
# =============================================================================
#
# Za kombinaciju S od sedam različitih brojeva:
#
# w_i = exp(lambda * Q_i)
#
# D(S) = mean(Q_i^2) - mean(Q_i)^2
#
# D(S) je kolektivna disperzija kvantnih odgovora.
#
# P(S) = product_(i in S) w_i * (1 + gamma*D(S)) / Z
#
# Pozitivna gamma favorizuje različite nivoe hrapavosti.
# Negativna gamma favorizuje slične nivoe hrapavosti.
#
# Smer određuje hronološka validacija.
#
# =============================================================================

def predictive_weights(
    scores,
    strength,
):

    scaled = (
        strength * scores
    )

    scaled -= np.max(
        scaled,
        axis=-1,
        keepdims=True,
    )

    weights = np.exp(
        scaled
    )

    require(
        np.all(weights > 0.0),
        "Neispravne prediktivne mase.",
    )

    check_finite(
        weights,
        "Predictive weights",
    )

    return weights


def collective_dispersion(
    sum_scores,
    sum_squares,
    required=DRAW_SIZE,
):

    require(
        required > 0,
        "Neispravna kardinalnost disperzije.",
    )

    mean = (
        sum_scores / required
    )

    variance = (
        sum_squares / required
        - mean * mean
    )

    return np.maximum(
        variance,
        0.0,
    )


# =============================================================================
# EXACT MOMENT NORMALIZATION
# =============================================================================
#
# Za skup S definišemo:
#
# P_S = product_i w_i
# A_S = sum_i Q_i
# B_S = sum_i Q_i^2
#
# Za svaki broj izabranih članova k čuvaju se:
#
# Z[k] = sum P_S
# M[k] = sum P_S*A_S
# R[k] = sum P_S*A_S^2
# T[k] = sum P_S*B_S
#
# Dodavanjem novog člana sa skorom q i masom w:
#
# Z' += w*Z
# M' += w*(M + q*Z)
# R' += w*(R + 2*q*M + q^2*Z)
# T' += w*(T + q^2*Z)
#
# Završna normalizacija:
#
# Z_total = Z[7] + gamma*(T[7]/7 - R[7]/49)
#
# =============================================================================

def exact_moment_partition(
    weights,
    scores,
    required=DRAW_SIZE,
):

    require(
        weights.ndim == 2
        and weights.shape == scores.shape,
        "Neispravne dimenzije momentne particije.",
    )

    batch, size = weights.shape

    require(
        1 <= required <= size,
        "Nemoguca kardinalnost.",
    )

    shape = (
        batch,
        required + 1,
    )

    z = np.zeros(
        shape,
        dtype=np.float64,
    )

    m = np.zeros_like(
        z
    )

    r = np.zeros_like(
        z
    )

    t = np.zeros_like(
        z
    )

    z[:, 0] = 1.0

    for index in range(size):

        q = scores[
            :,
            index,
        ][:, None]

        q2 = q * q

        w = weights[
            :,
            index,
        ][:, None]

        limit = min(
            index + 1,
            required,
        )

        previous_z = z[
            :,
            :limit,
        ].copy()

        previous_m = m[
            :,
            :limit,
        ].copy()

        previous_r = r[
            :,
            :limit,
        ].copy()

        previous_t = t[
            :,
            :limit,
        ].copy()

        z[
            :,
            1:limit + 1,
        ] += (
            w * previous_z
        )

        m[
            :,
            1:limit + 1,
        ] += (
            w
            * (
                previous_m
                + q * previous_z
            )
        )

        r[
            :,
            1:limit + 1,
        ] += (
            w
            * (
                previous_r
                + 2.0 * q * previous_m
                + q2 * previous_z
            )
        )

        t[
            :,
            1:limit + 1,
        ] += (
            w
            * (
                previous_t
                + q2 * previous_z
            )
        )

    base = z[
        :,
        required,
    ]

    dispersion_mass = (
        t[:, required] / required
        - r[:, required] / (required ** 2)
    )

    tolerance = (
        1.0e-10 * np.maximum(base, 1.0)
    )

    require(
        np.all(
            dispersion_mass >= -tolerance
        ),
        "Negativna momentna masa disperzije.",
    )

    dispersion_mass = np.maximum(
        dispersion_mass,
        0.0,
    )

    require(
        np.all(base > 0.0),
        "Nulta osnovna particija.",
    )

    require(
        np.all(
            dispersion_mass <= base + tolerance
        ),
        "Neispravna kolektivna disperzija.",
    )

    check_finite(
        base,
        "Base partition",
    )

    check_finite(
        dispersion_mass,
        "Dispersion partition",
    )

    return (
        base,
        dispersion_mass,
    )


def combine_partition(
    base,
    dispersion_mass,
    coupling,
):

    require(
        coupling > -1.0,
        "Neispravna kolektivna sprega.",
    )

    partition = (
        base
        + coupling * dispersion_mass
    )

    require(
        np.all(partition > 0.0),
        "Nulta zajednicka particija.",
    )

    check_finite(
        partition,
        "Joint partition",
    )

    return partition


# =============================================================================
# VALIDATION AND TEST
# =============================================================================

def evaluate_scores(
    scores,
    targets,
    strengths,
    couplings,
):

    require(
        scores.shape == targets.shape,
        "Neuskladjeni prediktivni skorovi i ciljevi.",
    )

    target_sum = np.sum(
        scores * targets,
        axis=1,
    )

    target_square_sum = np.sum(
        scores * scores * targets,
        axis=1,
    )

    target_dispersion = collective_dispersion(
        target_sum,
        target_square_sum,
    )

    results = {}

    for strength in strengths:

        weights = predictive_weights(
            scores,
            strength,
        )

        base, dispersion_mass = (
            exact_moment_partition(
                weights,
                scores,
            )
        )

        target_individual_log_mass = np.sum(
            np.log(weights)
            * targets,
            axis=1,
        )

        for coupling in couplings:

            partition = combine_partition(
                base,
                dispersion_mass,
                coupling,
            )

            target_factor = (
                1.0
                + coupling * target_dispersion
            )

            require(
                np.all(target_factor > 0.0),
                "Neispravan faktor ciljne kombinacije.",
            )

            log_probability = (
                target_individual_log_mass
                + np.log(target_factor)
                - np.log(partition)
            )

            check_finite(
                log_probability,
                "Joint log probability",
            )

            require(
                np.all(
                    log_probability <= 1.0e-8
                ),
                "Verovatnoca kombinacije je veca od jedan.",
            )

            results[
                (strength, coupling)
            ] = float(
                -np.mean(log_probability)
            )

    return results


# =============================================================================
# CHRONOLOGICAL PARAMETER SELECTION
# =============================================================================

def select_parameters(
    occupation,
    train_end,
    validation_end,
):

    best_nll = float("inf")

    best_parameters = None

    available = occupation[
        :validation_end
    ]

    targets = available[
        train_end:validation_end
    ]

    for decay in TEMPORAL_DECAYS:

        signal = temporal_signal(
            available,
            decay,
        )

        for a in WEIERSTRASS_A:

            for b in WEIERSTRASS_B:

                amplitudes = build_quantum_amplitudes(
                    signal,
                    a,
                    b,
                )

                model = fit_quantum_model(
                    amplitudes,
                    available,
                    train_end,
                )

                validation_amplitudes = amplitudes[
                    train_end - 1:
                    validation_end - 1
                ]

                scores = quantum_scores_batch(
                    validation_amplitudes,
                    model,
                )

                results = evaluate_scores(
                    scores,
                    targets,
                    QUANTUM_STRENGTHS,
                    DISPERSION_COUPLINGS,
                )

                for (
                    strength,
                    coupling,
                ), nll in results.items():

                    if nll < best_nll:

                        best_nll = nll

                        best_parameters = Parameters(
                            a=a,
                            b=b,
                            decay=decay,
                            quantum_strength=strength,
                            dispersion_coupling=coupling,
                        )

    require(
        best_parameters is not None
        and np.isfinite(best_nll),
        "Validacija nije pronasla ispravan model.",
    )

    return (
        best_parameters,
        best_nll,
    )


# =============================================================================
# DIRECT COMBINATION MASS
# =============================================================================

def direct_log_mass(
    numbers,
    weights,
    scores,
    coupling,
):

    indices = np.asarray(
        numbers,
        dtype=np.int64,
    ) - 1

    selected_scores = scores[
        indices
    ]

    dispersion = float(
        np.var(
            selected_scores,
            ddof=0,
        )
    )

    factor = (
        1.0
        + coupling * dispersion
    )

    require(
        factor > 0.0,
        "Neispravna masa kombinacije.",
    )

    log_mass = (
        float(
            np.log(
                weights[indices]
            ).sum()
        )
        + math.log(factor)
    )

    return (
        float(log_mass),
        dispersion,
    )


# =============================================================================
# EXHAUSTIVE GLOBAL MAP
# =============================================================================
#
# Svaka sedmorka ima jedinstvenu dekompoziciju:
#
# prva tri broja + poslednja četiri broja
#
# Poslednja četiri broja obrađuju se vektorizovano.
#
# Nema nasumičnog uzorkovanja.
# Nema heurističkog skraćivanja prostora.
#
# Istovremeno se nezavisno izračunava ukupna
# prediktivna masa svih kombinacija.
#
# =============================================================================

def exhaustive_global_map(
    weights,
    scores,
    coupling,
    max_run=MAX_CONSECUTIVE,
):

    size = len(weights)

    require(
        size >= DRAW_SIZE,
        "Nedovoljno kandidata za globalni MAP.",
    )

    require(
        len(scores) == size,
        "Neuskladjeni MAP podaci.",
    )

    require(
        max_run == 4,
        "Dekoder zahteva maksimalno cetiri uzastopna broja.",
    )

    require(
        np.all(weights > 0.0),
        "Neispravne MAP mase.",
    )

    log_weights = np.log(
        weights
    )

    score_squares = (
        scores * scores
    )

    best_score = -np.inf
    best_numbers = None

    free_score = -np.inf
    free_numbers = None

    total_mass = 0.0

    combination_count = 0

    # Treći broj određuje razdvajanje između
    # prve trojke i poslednje četvorke.

    for third in range(
        2,
        size - 4,
    ):

        suffix = np.asarray(
            list(
                combinations(
                    range(
                        third + 1,
                        size,
                    ),
                    4,
                )
            ),
            dtype=np.int64,
        )

        if len(suffix) == 0:
            continue

        suffix_log = np.sum(
            log_weights[suffix],
            axis=1,
        )

        suffix_sum = np.sum(
            scores[suffix],
            axis=1,
        )

        suffix_square_sum = np.sum(
            score_squares[suffix],
            axis=1,
        )

        # Niz od pet uzastopnih članova može početi
        # na prvoj, drugoj ili trećoj poziciji sedmorke.
        #
        # Za sortirane različite brojeve uslov:
        #
        # number[i+4] - number[i] == 4
        #
        # egzaktno identifikuje pet uzastopnih brojeva.

        third_conflict = (
            suffix[:, 3] - third == 4
        )

        for second in range(
            1,
            third,
        ):

            second_conflict = (
                suffix[:, 2] - second == 4
            )

            fixed_conflict = (
                third_conflict
                | second_conflict
            )

            for first in range(second):

                prefix_log = (
                    log_weights[first]
                    + log_weights[second]
                    + log_weights[third]
                )

                prefix_sum = (
                    scores[first]
                    + scores[second]
                    + scores[third]
                )

                prefix_square_sum = (
                    score_squares[first]
                    + score_squares[second]
                    + score_squares[third]
                )

                full_sum = (
                    prefix_sum
                    + suffix_sum
                )

                full_square_sum = (
                    prefix_square_sum
                    + suffix_square_sum
                )

                dispersion = collective_dispersion(
                    full_sum,
                    full_square_sum,
                )

                factor = (
                    1.0
                    + coupling * dispersion
                )

                require(
                    np.all(factor > 0.0),
                    "Neispravna disperzija u MAP enumeraciji.",
                )

                log_mass = (
                    prefix_log
                    + suffix_log
                    + np.log(factor)
                )

                total_mass += float(
                    np.exp(log_mass).sum()
                )

                combination_count += len(
                    suffix
                )

                # -------------------------------------------------------------
                # Neograničeni maksimum.
                # -------------------------------------------------------------

                free_index = int(
                    np.argmax(log_mass)
                )

                local_free_score = float(
                    log_mass[free_index]
                )

                if local_free_score > free_score:

                    free_score = local_free_score

                    free_numbers = (
                        first + 1,
                        second + 1,
                        third + 1,
                        *tuple(
                            int(index) + 1
                            for index in suffix[free_index]
                        ),
                    )

                # -------------------------------------------------------------
                # Ograničeni globalni maksimum.
                # -------------------------------------------------------------

                first_conflict = (
                    suffix[:, 1] - first == 4
                )

                invalid = (
                    fixed_conflict
                    | first_conflict
                )

                if np.all(invalid):
                    continue

                allowed_log_mass = np.where(
                    invalid,
                    -np.inf,
                    log_mass,
                )

                best_index = int(
                    np.argmax(
                        allowed_log_mass
                    )
                )

                local_score = float(
                    allowed_log_mass[
                        best_index
                    ]
                )

                candidate = (
                    first + 1,
                    second + 1,
                    third + 1,
                    *tuple(
                        int(index) + 1
                        for index in suffix[best_index]
                    ),
                )

                if (
                    local_score > best_score
                    or (
                        local_score == best_score
                        and (
                            best_numbers is None
                            or candidate < best_numbers
                        )
                    )
                ):

                    best_score = local_score
                    best_numbers = candidate

    expected = math.comb(
        size,
        DRAW_SIZE,
    )

    require(
        combination_count == expected,
        f"Enumeracija je obradila {combination_count} "
        f"umesto {expected} kombinacija.",
    )

    require(
        best_numbers is not None
        and free_numbers is not None,
        "Globalni MAP nije pronadjen.",
    )

    require(
        np.isfinite(total_mass)
        and total_mass > 0.0,
        "Neispravna ukupna enumerisana masa.",
    )

    return (
        best_numbers,
        float(best_score),
        free_numbers,
        float(free_score),
        float(total_mass),
        combination_count,
    )


# =============================================================================
# COMBINATION CHECKS
# =============================================================================

def longest_run(numbers):

    if not numbers:
        return 0

    current = 1
    longest = 1

    for previous, following in zip(
        numbers,
        numbers[1:],
    ):

        if following == previous + 1:

            current += 1

        else:

            current = 1

        longest = max(
            longest,
            current,
        )

    return longest


def verify_combination(numbers):

    require(
        len(numbers) == DRAW_SIZE,
        "NEXT nema sedam brojeva.",
    )

    require(
        len(set(numbers)) == DRAW_SIZE,
        "NEXT sadrzi ponovljene brojeve.",
    )

    require(
        min(numbers) >= 1
        and max(numbers) <= N_NUMBERS,
        "NEXT je izvan dozvoljenog opsega.",
    )

    require(
        tuple(sorted(numbers)) == numbers,
        "NEXT nije uredjen.",
    )

    require(
        longest_run(numbers) <= MAX_CONSECUTIVE,
        "NEXT ima vise od cetiri uzastopna broja.",
    )


# =============================================================================
# NEXT PREDICTION
# =============================================================================

def predict_next(
    amplitudes,
    model,
    parameters,
):

    # Direktna Qiskit Statevector evolucija
    # svih 39 kandidata.

    scores, evolved_states = direct_qiskit_next(
        amplitudes[-1],
        model,
    )

    # Nezavisna provera kompilovanog Qiskit operatora.

    batch_scores = quantum_scores_batch(
        amplitudes[-1],
        model,
    )

    require(
        np.allclose(
            scores,
            batch_scores,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        "Direktna i vektorizovana Qiskit evolucija se razlikuju.",
    )

    weights = predictive_weights(
        scores,
        parameters.quantum_strength,
    )

    coupling = (
        parameters.dispersion_coupling
    )

    # -------------------------------------------------------------------------
    # Egzaktna momentna normalizacija.
    # -------------------------------------------------------------------------

    base, dispersion_mass = exact_moment_partition(
        weights[None, :],
        scores[None, :],
    )

    partition = float(
        combine_partition(
            base,
            dispersion_mass,
            coupling,
        )[0]
    )

    # -------------------------------------------------------------------------
    # Globalni MAP i nezavisna potpuna normalizacija.
    # -------------------------------------------------------------------------

    (
        numbers,
        score,
        free_numbers,
        free_score,
        enumerated_partition,
        count,
    ) = exhaustive_global_map(
        weights,
        scores,
        coupling,
    )

    require(
        count == EXPECTED_COMBINATIONS,
        "Nisu obradjene sve kombinacije 7/39.",
    )

    require(
        math.isclose(
            partition,
            enumerated_partition,
            rel_tol=1.0e-9,
            abs_tol=1.0e-8,
        ),
        "Momentna i potpuna normalizacija se ne slazu.",
    )

    verify_combination(
        numbers
    )

    require(
        score <= free_score + 1.0e-9,
        "Ograniceni maksimum je veci od neogranicenog.",
    )

    if longest_run(free_numbers) <= MAX_CONSECUTIVE:

        require(
            math.isclose(
                score,
                free_score,
                rel_tol=1.0e-9,
                abs_tol=1.0e-9,
            ),
            "Maksimum je promenjen bez aktivnog ogranicenja.",
        )

    direct_score, dispersion = direct_log_mass(
        numbers,
        weights,
        scores,
        coupling,
    )

    require(
        math.isclose(
            direct_score,
            score,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Direktna i MAP log-masa se razlikuju.",
    )

    log_probability = (
        score - math.log(partition)
    )

    require(
        np.isfinite(log_probability)
        and log_probability <= 1.0e-8,
        "Neispravna NEXT log-verovatnoca.",
    )

    if DETAILS:

        print(
            "Enumerated combinations:",
            count,
        )

        print(
            "Moment partition:",
            partition,
        )

        print(
            "Enumeration partition:",
            enumerated_partition,
        )

        print(
            "Collective dispersion:",
            dispersion,
        )

    return (
        numbers,
        scores,
        weights,
        evolved_states,
        dispersion,
        log_probability,
        free_numbers,
    )


# =============================================================================
# CHRONOLOGICAL BOUNDARIES
# =============================================================================

def chronological_boundaries(n):

    train_end = int(
        n * TRAIN_FRACTION
    )

    validation_end = int(
        n
        * (
            TRAIN_FRACTION
            + VALIDATION_FRACTION
        )
    )

    require(
        LONG_LAG < train_end < validation_end < n,
        "Neispravna hronoloska podela.",
    )

    return (
        train_end,
        validation_end,
    )


# =============================================================================
# PROCESS SINGLE CSV
# =============================================================================

def process_file(path):

    draws = load_csv(
        path
    )

    occupation = encode_draws(
        draws
    )

    n = len(draws)

    train_end, validation_end = (
        chronological_boundaries(
            n
        )
    )

    # -------------------------------------------------------------------------
    # 1. Hronološka validacija.
    # -------------------------------------------------------------------------

    parameters, validation_nll = select_parameters(
        occupation,
        train_end,
        validation_end,
    )

    # -------------------------------------------------------------------------
    # 2. Konstrukcija vremenskog signala sa zaključanim parametrima.
    # -------------------------------------------------------------------------

    signal = temporal_signal(
        occupation,
        parameters.decay,
    )

    amplitudes = build_quantum_amplitudes(
        signal,
        parameters.a,
        parameters.b,
    )

    # -------------------------------------------------------------------------
    # 3. Nezavisan test.
    # -------------------------------------------------------------------------

    test_model = fit_quantum_model(
        amplitudes,
        occupation,
        validation_end,
    )

    test_scores = quantum_scores_batch(
        amplitudes[
            validation_end - 1:
            n - 1
        ],
        test_model,
    )

    test_targets = occupation[
        validation_end:n
    ]

    test_results = evaluate_scores(
        test_scores,
        test_targets,
        (
            parameters.quantum_strength,
        ),
        (
            parameters.dispersion_coupling,
        ),
    )

    test_nll = test_results[
        (
            parameters.quantum_strength,
            parameters.dispersion_coupling,
        )
    ]

    require(
        np.isfinite(test_nll),
        f"{path.name}: neispravan TEST NLL.",
    )

    # -------------------------------------------------------------------------
    # 4. Završno učenje na svim prethodnim istorijskim prelazima.
    # -------------------------------------------------------------------------

    final_model = fit_quantum_model(
        amplitudes,
        occupation,
        n,
    )

    require(
        final_model.transitions == n - 1,
        "Nisu obradjeni svi istorijski prelazi.",
    )

    # -------------------------------------------------------------------------
    # 5. NEXT.
    # -------------------------------------------------------------------------

    (
        numbers,
        next_scores,
        weights,
        evolved_states,
        dispersion,
        log_probability,
        free_numbers,
    ) = predict_next(
        amplitudes,
        final_model,
        parameters,
    )

    if DETAILS:

        print()
        print(path.name)
        print("Kola:", n)
        print("Trening:", train_end)
        print("Validacija:", validation_end - train_end)
        print("Test:", n - validation_end)
        print("Prelazi:", final_model.transitions)
        print("Weierstrass a:", parameters.a)
        print("Weierstrass b:", parameters.b)
        print("Temporal decay:", parameters.decay)

        print(
            "Quantum strength:",
            parameters.quantum_strength,
        )

        print(
            "Dispersion coupling:",
            parameters.dispersion_coupling,
        )

        print(
            "Learned phases:",
            final_model.phases,
        )

        print(
            "NEXT log P:",
            log_probability,
        )

        print(
            "Unconstrained MAP:",
            format_numbers(free_numbers),
        )

    return Result(
        filename=path.name,
        validation_nll=validation_nll,
        test_nll=test_nll,
        next_numbers=numbers,
        parameters=parameters,
        next_scores=next_scores.copy(),
        next_weights=weights.copy(),
        next_amplitudes=evolved_states.copy(),
        quantum_phases=final_model.phases.copy(),
        next_dispersion=dispersion,
        next_log_probability=log_probability,
        unconstrained_next=free_numbers,
        history=draws.copy(),
    )


# =============================================================================
# INTERNAL CHECK: WEIERSTRASS SERIES
# =============================================================================

def check_weierstrass_series():

    values = np.array(
        [
            0.0,
            0.031,
            0.117,
            0.315,
            0.501,
            0.793,
            1.0,
        ],
        dtype=np.float64,
    )

    for a in WEIERSTRASS_A:

        for b in WEIERSTRASS_B:

            amplitudes, frequencies = (
                harmonic_parameters(
                    a,
                    b,
                )
            )

            complex_series = complex_harmonics(
                values,
                amplitudes,
                frequencies,
            )

            real_sum = complex_series.real.sum(
                axis=1
            )

            direct = np.zeros_like(
                values
            )

            for level in range(N_HARMONICS):

                direct += (
                    (a ** level)
                    * np.cos(
                        math.pi
                        * (b ** level)
                        * values
                    )
                )

            require(
                np.allclose(
                    real_sum,
                    direct,
                    atol=1.0e-9,
                    rtol=1.0e-9,
                ),
                "Kompleksna i realna Weierstrassova suma se razlikuju.",
            )


# =============================================================================
# INTERNAL CHECK: TEMPORAL CAUSALITY
# =============================================================================

def check_temporal_causality():

    occupation = np.zeros(
        (
            80,
            N_NUMBERS,
        ),
        dtype=np.float64,
    )

    for t in range(len(occupation)):

        indices = (
            7 * t
            + 5 * np.arange(DRAW_SIZE)
        ) % N_NUMBERS

        occupation[t, indices] = 1.0

    full_signal = temporal_signal(
        occupation,
        0.93,
    )

    full_amplitudes = build_quantum_amplitudes(
        full_signal,
        0.70,
        3,
    )

    for cutoff in (
        1,
        3,
        9,
        15,
        31,
        57,
    ):

        partial_signal = temporal_signal(
            occupation[:cutoff],
            0.93,
        )

        partial_amplitudes = build_quantum_amplitudes(
            partial_signal,
            0.70,
            3,
        )

        require(
            np.allclose(
                partial_signal,
                full_signal[:cutoff],
                atol=1.0e-12,
                rtol=1.0e-12,
            ),
            "Buduci podaci menjaju raniji vremenski signal.",
        )

        require(
            np.allclose(
                partial_amplitudes,
                full_amplitudes[:cutoff],
                atol=1.0e-10,
                rtol=1.0e-10,
            ),
            "Buduci podaci menjaju ranije kvantne amplitude.",
        )


# =============================================================================
# INTERNAL CHECK: QISKIT INTERFERENCE
# =============================================================================

def check_quantum_interference():

    phases = np.zeros(
        N_HARMONICS,
        dtype=np.float64,
    )

    circuit = build_quantum_circuit(
        phases
    )

    # Dve identične vremenske grane.
    # Sva masa mora završiti u konstruktivnoj grani.

    identical = np.ones(
        HILBERT_DIM,
        dtype=np.complex128,
    )

    identical /= math.sqrt(
        HILBERT_DIM
    )

    evolved = Statevector(
        identical
    ).evolve(
        circuit
    )

    probabilities = np.abs(
        evolved.data
    ) ** 2

    require(
        abs(
            float(probabilities[0]) - 1.0
        ) < 1.0e-9,
        "Konstruktivna interferencija nije ispravna.",
    )

    # Potpuno suprotne vremenske grane.

    opposite = identical.copy()

    opposite[
        N_HARMONICS:
    ] *= -1.0

    evolved = Statevector(
        opposite
    ).evolve(
        circuit
    )

    probabilities = np.abs(
        evolved.data
    ) ** 2

    require(
        abs(
            float(
                probabilities[N_HARMONICS]
            ) - 1.0
        ) < 1.0e-9,
        "Destruktivna interferencija nije ispravna.",
    )

    # Nejednake kompleksne amplitude.

    values = np.arange(
        1,
        HILBERT_DIM + 1,
        dtype=np.float64,
    )

    amplitudes = (
        np.sin(
            0.31 * values
        )
        + 1j
        * np.cos(
            0.47 * values
        )
    )

    amplitudes /= np.linalg.norm(
        amplitudes
    )

    phases = np.arange(
        N_HARMONICS,
        dtype=np.float64,
    ) * 0.27

    circuit = build_quantum_circuit(
        phases
    )

    operator = np.asarray(
        Operator(circuit).data
    )

    direct = Statevector(
        amplitudes
    ).evolve(
        circuit
    ).data

    compiled = (
        operator @ amplitudes
    )

    require(
        np.allclose(
            direct,
            compiled,
            atol=1.0e-10,
            rtol=1.0e-10,
        ),
        "Qiskit Statevector i Operator se razlikuju.",
    )


# =============================================================================
# INTERNAL CHECK: MOMENT NORMALIZATION
# =============================================================================

def check_moment_normalization():

    size = 12

    positions = np.arange(
        size,
        dtype=np.float64,
    )

    scores = (
        0.65
        * np.sin(
            0.37 * positions + 0.12
        )
        + 0.15
        * np.cos(
            0.53 * positions
        )
    )

    weights = predictive_weights(
        scores,
        0.73,
    )

    base, dispersion_mass = exact_moment_partition(
        weights[None, :],
        scores[None, :],
    )

    brute_base = 0.0
    brute_dispersion = 0.0

    for selected in combinations(
        range(size),
        DRAW_SIZE,
    ):

        indices = np.asarray(
            selected,
            dtype=np.int64,
        )

        mass = float(
            np.prod(
                weights[indices]
            )
        )

        variance = float(
            np.var(
                scores[indices],
                ddof=0,
            )
        )

        brute_base += mass

        brute_dispersion += (
            mass * variance
        )

    require(
        math.isclose(
            float(base[0]),
            brute_base,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Osnovna momentna particija nije ispravna.",
    )

    require(
        math.isclose(
            float(dispersion_mass[0]),
            brute_dispersion,
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Momentna disperzija nije ispravna.",
    )


# =============================================================================
# INTERNAL CHECK: GLOBAL MAP
# =============================================================================

def check_exact_global_map():

    size = 12

    positions = np.arange(
        size,
        dtype=np.float64,
    )

    scores = (
        0.60
        * np.sin(
            positions * 0.37 + 0.11
        )
        + 0.20
        * np.cos(
            positions * 0.29
        )
    )

    weights = predictive_weights(
        scores,
        -0.65,
    )

    for coupling in (
        -0.75,
        0.35,
        1.50,
    ):

        (
            numbers,
            score,
            free_numbers,
            free_score,
            partition,
            count,
        ) = exhaustive_global_map(
            weights,
            scores,
            coupling,
        )

        brute_partition = 0.0

        brute_free = -np.inf

        brute_constrained = -np.inf

        for candidate in combinations(
            range(1, size + 1),
            DRAW_SIZE,
        ):

            candidate_score, variance = direct_log_mass(
                candidate,
                weights,
                scores,
                coupling,
            )

            brute_partition += math.exp(
                candidate_score
            )

            brute_free = max(
                brute_free,
                candidate_score,
            )

            if longest_run(candidate) <= MAX_CONSECUTIVE:

                brute_constrained = max(
                    brute_constrained,
                    candidate_score,
                )

        require(
            count == math.comb(
                size,
                DRAW_SIZE,
            ),
            "Pogresan broj enumerisanih kombinacija.",
        )

        require(
            math.isclose(
                partition,
                brute_partition,
                rel_tol=1.0e-9,
                abs_tol=1.0e-9,
            ),
            "Potpuna particija se ne slaze sa proverom.",
        )

        require(
            math.isclose(
                score,
                brute_constrained,
                rel_tol=1.0e-9,
                abs_tol=1.0e-9,
            ),
            "Ograniceni globalni maksimum nije ispravan.",
        )

        require(
            math.isclose(
                free_score,
                brute_free,
                rel_tol=1.0e-9,
                abs_tol=1.0e-9,
            ),
            "Neograniceni globalni maksimum nije ispravan.",
        )


# =============================================================================
# INTERNAL CHECK: BOUNDARY CASES
# =============================================================================

def check_boundary_cases():

    size = 12

    weights = np.ones(
        (1, size),
        dtype=np.float64,
    )

    scores = np.full(
        (1, size),
        0.25,
        dtype=np.float64,
    )

    for required in (
        1,
        2,
        5,
        7,
        12,
    ):

        base, dispersion = exact_moment_partition(
            weights,
            scores,
            required=required,
        )

        expected = float(
            math.comb(
                size,
                required,
            )
        )

        require(
            math.isclose(
                float(base[0]),
                expected,
                rel_tol=1.0e-10,
                abs_tol=1.0e-10,
            ),
            "Neispravna granicna particija.",
        )

        require(
            abs(
                float(dispersion[0])
            ) < 1.0e-9,
            "Jednaki skorovi imaju nenultu disperziju.",
        )

    # Namerno najjača nedozvoljena kombinacija.

    strong = np.ones(
        size,
        dtype=np.float64,
    )

    strong[:7] = 3.0

    (
        numbers,
        score,
        free_numbers,
        free_score,
        partition,
        count,
    ) = exhaustive_global_map(
        strong,
        scores[0],
        0.50,
    )

    require(
        free_numbers == (
            1, 2, 3, 4, 5, 6, 7
        ),
        "Pogresan neograniceni granicni maksimum.",
    )

    require(
        longest_run(numbers) <= MAX_CONSECUTIVE,
        "Prekrseno ogranicenje uzastopnih brojeva.",
    )

    require(
        math.isclose(
            score,
            6.0 * math.log(3.0),
            rel_tol=1.0e-9,
            abs_tol=1.0e-9,
        ),
        "Pogresan ograniceni granicni maksimum.",
    )

    require(
        EXPECTED_COMBINATIONS == 15380937,
        "Pogresan broj kombinacija Loto 7/39.",
    )


def run_internal_checks():

    check_weierstrass_series()

    check_temporal_causality()

    check_quantum_interference()

    check_moment_normalization()

    check_exact_global_map()

    check_boundary_cases()


# =============================================================================
# DUPLICATE NEXT DIAGNOSTICS
# =============================================================================

def check_duplicate_results(results):

    for first, second in combinations(
        results,
        2,
    ):

        if first.next_numbers != second.next_numbers:
            continue

        same_history = np.array_equal(
            first.history,
            second.history,
        )

        phase_difference = float(
            np.max(
                np.abs(
                    np.exp(
                        1j * first.quantum_phases
                    )
                    - np.exp(
                        1j * second.quantum_phases
                    )
                )
            )
        )

        amplitude_difference = float(
            np.max(
                np.abs(
                    first.next_amplitudes
                    - second.next_amplitudes
                )
            )
        )

        score_difference = float(
            np.max(
                np.abs(
                    first.next_scores
                    - second.next_scores
                )
            )
        )

        weight_difference = float(
            np.max(
                np.abs(
                    first.next_weights
                    - second.next_weights
                )
            )
        )

        same_coupling = (
            first.parameters.dispersion_coupling
            == second.parameters.dispersion_coupling
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if same_history:

            print("Ulazne istorije su identicne.")

        elif (
            phase_difference < 1.0e-11
            and amplitude_difference < 1.0e-11
            and score_difference < 1.0e-11
            and weight_difference < 1.0e-11
            and same_coupling
        ):

            print("Razlicite istorije daju isti model.")
            print("Proveriti degeneraciju kvantne evolucije.")

        elif (
            score_difference < 1.0e-11
            and weight_difference < 1.0e-11
            and same_coupling
        ):

            print("Razlicite amplitude daju iste izlazne mase.")

        else:

            print("Razliciti kvantni skorovi ili parametri.")
            print("Zajednicki MAP maksimum.")

        if DETAILS:

            print(
                "Phase difference:",
                phase_difference,
            )

            print(
                "Amplitude difference:",
                amplitude_difference,
            )

            print(
                "Score difference:",
                score_difference,
            )

            print(
                "Weight difference:",
                weight_difference,
            )


# =============================================================================
# OUTPUT
# =============================================================================

def format_numbers(numbers):

    return " ".join(
        f"{number:02d}"
        for number in numbers
    )


def print_header():

    print("=" * 66)
    print("Quantum Weierstrass Fractal Roughness V1")
    print("8 Harmonics | Multiscale Finite Differences")
    print("Qiskit 4 Qubits | Learned Phase Interference")
    print("Collective Dispersion | Exhaustive Global MAP")
    print("=" * 66)


def print_result(result):

    print()

    print(result.filename)

    print(
        f"VALIDACIJA | NLL {result.validation_nll:.8f}"
    )

    print(
        f"TEST       | NLL {result.test_nll:.8f}"
    )

    print(
        f"NEXT       | {format_numbers(result.next_numbers)}"
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    print_header()

    require(
        len(FILES) == 3,
        "Potrebna su tacno tri CSV fajla.",
    )

    require(
        len(set(FILES)) == 3,
        "CSV putanje moraju biti razlicite.",
    )

    for path in FILES:

        if not path.is_file():

            raise FileNotFoundError(
                f"CSV nije pronadjen: {path}"
            )

    run_internal_checks()

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    require(
        len(results) == 3,
        "Nisu obradjena sva tri CSV fajla.",
    )

    check_duplicate_results(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Weierstrass Fractal Roughness V1
8 Harmonics | Multiscale Finite Differences
Qiskit 4 Qubits | Learned Phase Interference
Collective Dispersion | Exhaustive Global MAP
==================================================================

loto7_4744_k103.csv
VALIDACIJA | NLL 16.54780338
TEST       | NLL 16.54862426
NEXT       | 04 07 17 24 28 36 39

loto7_4744_k103_loto_2994.csv
VALIDACIJA | NLL 16.54555259
TEST       | NLL 16.55436335
NEXT       | 01 05 06 08 10 33 39

loto7_4744_k103_loto_plus_1750.csv
VALIDACIJA | NLL 16.54013434
TEST       | NLL 16.55820985
NEXT       | 08 13 14 26 32 35 39

==================================================================
"""



"""
Weierstrassova funkcija — neprekidnu funkciju koja nigde nema konačan izvod.

Za moj NEXT:
- Konstrukcija posebne Weierstrassove reprezentacije za svaki od 39 brojeva.
- Analiza nepravilnosti na više vremenskih skala.
- Merenje lokalne hrapavosti pomoću konačnih razlika.
- Kvantna superpozicija oscilacija različitih frekvencija.
- Qiskit interferencija između grubih i finih struktura istorije.
- Zajednička prediktivna raspodela sedmorke.
Proučavam promenu nepravilnosti signala sa promenom skale.

Kvantno prediktivno jezgro bez klasičnog ML regresora.


- Weierstrassova funkcija sa osam harmonika.
- Analiza hrapavosti na kratkoj i dugoj vremenskoj skali.
- Qiskit sa 4 kubita i 16 kompleksnih amplituda.
- Učenje relativnih faza iz istorijskih prelaza.
- Kolektivna disperzija kvantnih stanja sedmorke.
- Egzaktna normalizacija i globalni MAP nad svih 15.380.937 kombinacija.

Qiskit amplitude direktno određuju pojedinačne i zajedničke prediktivne mase.

Završna normalizacija proverava se na dva nezavisna načina — momentnim dinamičkim programiranjem i potpunom enumeracijom svih 15.380.937 sedmorki za svaki CSV.

Osam harmonika predstavlja konačnu aproksimaciju Weierstrassove funkcije. 
Model meri promene na različitim skalama, dok validacija određuje da li prednost imaju kombinacije slične ili različite hrapavosti.
"""
