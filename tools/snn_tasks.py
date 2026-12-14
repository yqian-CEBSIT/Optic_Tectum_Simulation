from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import brainpy as bp
import brainpy.math as bm
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d

from five_ht_conventions import scaled_threshold_for_population


bm.enable_x64()
bm.set_platform("cpu")


INPUT_TYPES = ("RGC_SO", "RGC_S12", "RGC_S34", "RGC_S56", "RGC_SGC", "RGC_SAC")
INPUT_CHANNEL_GAINS = (1, 1, 1, 3, 3, 1)
DEFAULT_DT_SIM = 0.1
DEFAULT_INPUT_GAIN = 65
PREFERENCE_EPSILON = 1e-12


def set_random_seed(seed: int | None) -> None:
    if seed is None:
        return
    np.random.seed(seed)
    bm.random.seed(seed)


def simple_deconvolution(calcium_signal: np.ndarray, tau: float = 0.5, dt: float = 0.001) -> np.ndarray:
    n = len(calcium_signal)
    spikes = np.zeros(n)
    c_est = np.zeros(n)
    alpha = np.exp(-dt / tau)
    beta = max(dt / tau, 1e-6)

    for t in range(1, n):
        c_pred = c_est[t - 1] * alpha
        s_t = max(0, (calcium_signal[t] - c_pred) / beta)
        c_est[t] = c_pred + s_t * beta
        spikes[t] = s_t

    return spikes


@lru_cache(maxsize=16)
def _prepare_rgc_inputs_cached(
    excel_path: str,
    sheet_name: str,
    dt_sim: float,
    sim_duration: int,
    input_gain_coeff: float,
    calcium_response_lead_ms: int,
    calcium_tau_s: float,
    smoothing_window_s: float,
) -> np.ndarray:
    data = pd.read_excel(excel_path, header=None, names=['Time', 'RGC_SO', 'RGC_S12', 'RGC_S34', 'RGC_S56', 'RGC_SGC', 'RGC_SAC'], sheet_name=sheet_name)
    time_points = data["Time"].values
    calcium_signals = data.iloc[:, 1:7].values

    dt_data = float(np.median(np.diff(time_points)))
    spike_trains = np.zeros_like(calcium_signals)
    for i in range(6):
        spike_trains[:, i] = simple_deconvolution(
            calcium_signals[:, i], tau=calcium_tau_s, dt=dt_data
        )

    sigma = max(smoothing_window_s / dt_data, 1.0)
    firing_rates = np.zeros_like(spike_trains)
    for i in range(6):
        firing_rates[:, i] = gaussian_filter1d(spike_trains[:, i], sigma=sigma)

    sim_times = np.arange(0, sim_duration, dt_sim)
    rgc_inputs = np.zeros((len(sim_times), 6))
    data_times_ms = time_points * 1000 + calcium_response_lead_ms
    for i in range(6):
        interpolator = interp1d(
            data_times_ms,
            firing_rates[:, i],
            kind="linear",
            bounds_error=False,
            fill_value=(firing_rates[0, i], firing_rates[-1, i]),
        )
        rgc_inputs[:, i] = interpolator(sim_times)

    for i, gain in enumerate(INPUT_CHANNEL_GAINS):
        rgc_inputs[:, i] *= gain * input_gain_coeff
    return rgc_inputs


def prepare_rgc_inputs(
    excel_path: Path,
    *,
    sheet_name: str = "Sheet1",
    dt_sim: float,
    sim_duration: int,
    input_gain_coeff: float = DEFAULT_INPUT_GAIN,
    calcium_response_lead_ms: int = 0,
    calcium_tau_s: float = 0.5,
    smoothing_window_s: float = 0.1,
) -> tuple[object, object, object, object, object, object]:
    rgc_inputs = _prepare_rgc_inputs_cached(
        str(excel_path.resolve()),
        sheet_name,
        dt_sim,
        sim_duration,
        input_gain_coeff,
        calcium_response_lead_ms,
        calcium_tau_s,
        smoothing_window_s,
    )
    rgc_inputs_bm = bm.array(rgc_inputs)
    return tuple(rgc_inputs_bm[:, i] for i in range(6))  # type: ignore[return-value]


def load_neuron_config(neuron_number_csv: Path) -> tuple[list[str], dict[str, int]]:
    neuron_num_df = pd.read_csv(neuron_number_csv)
    neuron_types = neuron_num_df["Type"].tolist()
    neuron_numbers = neuron_num_df.set_index("Type")["number"].to_dict()
    return neuron_types, {key: int(value) for key, value in neuron_numbers.items()}


def load_connection_matrix(connection_csv: Path, *, decimals: int | None = None) -> np.ndarray:
    conn_prob_df = pd.read_csv(connection_csv, index_col=0)
    values = conn_prob_df.values.astype(float)
    return values.round(decimals) if decimals is not None else values


class Exponential(bp.Projection):
    def __init__(self, pre, post, prob, g_max, tau):
        super().__init__()
        self.proj = bp.dyn.ProjAlignPostMg2(
            pre=pre,
            delay=None,
            comm=bp.dnn.EventCSRLinear(bp.conn.FixedProb(prob, pre=pre.num, post=post.num), g_max),
            syn=bp.dyn.Expon.desc(post.num, tau=tau),
            out=bp.dyn.CUBA.desc(),
            post=post,
        )


class WholeOT(bp.DynSysGroup):
    def __init__(
        self,
        neuron_types: list[str],
        neuron_numbers: dict[str, int],
        conn_matrix: np.ndarray,
        *,
        method: str = "exp_auto",
        threshold_profile: str = "baseline",
        five_ht_modulation_strength: float = 1.0,
        excitatory_weight: float = 0.6,
        inhibitory_weight: float = -6.7,
        excitatory_tau_ms: float = 5.0,
        inhibitory_tau_ms: float = 10.0,
    ):
        super().__init__()
        self.neuron_types = neuron_types
        self.neurons = {}
        self.synapses = {}

        base_pars = dict(
            V_rest=-60.0,
            V_reset=-60.0,
            tau=20.0,
            tau_ref=5.0,
            R=1.0,
            V_initializer=bp.init.Normal(-55.0, 2.0),
            method=method,
        )

        for ntype in neuron_types:
            pars = dict(base_pars)
            pars["V_th"] = scaled_threshold_for_population(
                ntype, threshold_profile, five_ht_modulation_strength
            )
            neuron_group = bp.dyn.LifRef(int(neuron_numbers[ntype]), **pars)
            setattr(self, ntype, neuron_group)
            self.neurons[ntype] = neuron_group

        for i, src_type in enumerate(neuron_types):
            for j, tar_type in enumerate(neuron_types):
                prob = conn_matrix[i, j]
                if prob <= 0:
                    continue

                g_max = excitatory_weight
                tau = excitatory_tau_ms
                if src_type.startswith("I") or "I_" in src_type:
                    tau = inhibitory_tau_ms
                    g_max = inhibitory_weight

                syn_name = f"{src_type}_to_{tar_type}"
                synapse = Exponential(
                    pre=self.neurons[src_type],
                    post=self.neurons[tar_type],
                    prob=prob,
                    g_max=g_max,
                    tau=tau,
                )
                setattr(self, syn_name, synapse)
                self.synapses[syn_name] = synapse

    def update(self, inp1, inp2, inp3, inp4, inp5, inp6):
        self.RGC_SO(inp1)
        self.RGC_S12(inp2)
        self.RGC_S34(inp3)
        self.RGC_S56(inp4)
        self.RGC_SGC(inp5)
        self.RGC_SAC(inp6)

        for ntype in self.neuron_types:
            if ntype not in INPUT_TYPES:
                getattr(self, ntype)()

        for synapse in self.synapses.values():
            synapse()

        return self.TPN_O.spike, self.TPN_E.spike


def _as_float(value: object) -> float:
    return float(np.asarray(value))


def pathway_preference_index(tpn_e_auc: float, tpn_o_auc: float) -> float:
    total = float(tpn_e_auc) + float(tpn_o_auc)
    return (float(tpn_e_auc) - float(tpn_o_auc)) / (total + PREFERENCE_EPSILON)


def snr_ratio(signal: float, baseline: float, *, noise_floor_auc: float = 1.0) -> tuple[float, float, bool]:
    """Return signal/baseline SNR using a predeclared one-AUC-unit resolution floor."""
    if noise_floor_auc <= 0:
        raise ValueError("noise_floor_auc must be positive.")
    denominator = max(float(baseline), float(noise_floor_auc))
    return float(signal) / denominator, denominator, bool(float(baseline) < float(noise_floor_auc))


def run_spike_simulation(
    *,
    neuron_number_csv: Path,
    connection_csv: Path,
    input_excel: Path,
    input_sheet: str = "Sheet1",
    conn_round_decimals: int | None,
    sim_duration: int,
    dt_sim: float = DEFAULT_DT_SIM,
    calcium_response_lead_ms: int = 0,
    seed: int | None = None,
    threshold_profile: str = "baseline",
    input_gain_coeff: float = DEFAULT_INPUT_GAIN,
    calcium_tau_s: float = 0.5,
    smoothing_window_s: float = 0.1,
    excitatory_weight: float = 0.6,
    inhibitory_weight: float = -6.7,
    excitatory_tau_ms: float = 5.0,
    inhibitory_tau_ms: float = 10.0,
    five_ht_modulation_strength: float = 1.0,
) -> tuple[object, object, float]:
    set_random_seed(seed)
    neuron_types, neuron_numbers = load_neuron_config(neuron_number_csv)
    conn_matrix = load_connection_matrix(connection_csv, decimals=conn_round_decimals)
    inputs = prepare_rgc_inputs(
        input_excel,
        sheet_name=input_sheet,
        dt_sim=dt_sim,
        sim_duration=sim_duration,
        input_gain_coeff=input_gain_coeff,
        calcium_response_lead_ms=calcium_response_lead_ms,
        calcium_tau_s=calcium_tau_s,
        smoothing_window_s=smoothing_window_s,
    )

    net = WholeOT(
        neuron_types,
        neuron_numbers,
        conn_matrix,
        threshold_profile=threshold_profile,
        five_ht_modulation_strength=five_ht_modulation_strength,
        excitatory_weight=excitatory_weight,
        inhibitory_weight=inhibitory_weight,
        excitatory_tau_ms=excitatory_tau_ms,
        inhibitory_tau_ms=inhibitory_tau_ms,
    )

    def run_net(t, inp1, inp2, inp3, inp4, inp5, inp6):
        bp.share.save(t=t)
        return net(inp1, inp2, inp3, inp4, inp5, inp6)

    with bm.environment(dt=dt_sim):
        step_indices = bm.arange(len(inputs[0]))
        tpn_o_spike, tpn_e_spike = bm.for_loop(run_net, (step_indices, *inputs))

    return tpn_o_spike, tpn_e_spike, dt_sim


def run_accuracy_task(
    *,
    neuron_number_csv: Path,
    connection_csv: Path,
    input_excel: Path,
    stimulus: Literal["looming", "smd"],
    seed: int | None = None,
    **model_parameters: float,
) -> dict[str, float]:
    tpn_o_spike, tpn_e_spike, dt_sim = run_spike_simulation(
        neuron_number_csv=neuron_number_csv,
        connection_csv=connection_csv,
        input_excel=input_excel,
        conn_round_decimals=None,
        sim_duration=60000,
        dt_sim=DEFAULT_DT_SIM,
        calcium_response_lead_ms=0,
        seed=seed,
        **model_parameters,
    )
    rate1 = bp.measure.firing_rate(tpn_e_spike, width=1000.0)
    rate2 = bp.measure.firing_rate(tpn_o_spike, width=1000.0)

    analysis_start_idx = int(30000 / dt_sim)
    analysis_end_idx = analysis_start_idx + int(15000 / dt_sim)
    analysis_slice = slice(analysis_start_idx, analysis_end_idx)

    tpn_e_auc = _as_float(rate1[analysis_slice].sum())
    tpn_o_auc = _as_float(rate2[analysis_slice].sum())
    total = tpn_e_auc + tpn_o_auc
    if stimulus == "looming":
        accuracy = tpn_e_auc / total
    elif stimulus == "smd":
        accuracy = tpn_o_auc / total
    else:
        raise ValueError(f"Unknown stimulus: {stimulus}")

    return {
        "accuracy": accuracy,
        "tpn_e_auc": tpn_e_auc,
        "tpn_o_auc": tpn_o_auc,
    }


def run_snr_task(
    *,
    neuron_number_csv: Path,
    connection_csv: Path,
    input_excel: Path,
    seed: int | None = None,
    noise_floor_auc: float = 1.0,
    **model_parameters: float,
) -> dict[str, float]:
    tpn_o_spike, tpn_e_spike, dt_sim = run_spike_simulation(
        neuron_number_csv=neuron_number_csv,
        connection_csv=connection_csv,
        input_excel=input_excel,
        conn_round_decimals=None,
        sim_duration=30000,
        dt_sim=DEFAULT_DT_SIM,
        calcium_response_lead_ms=2000,
        seed=seed,
        **model_parameters,
    )
    rate1 = bp.measure.firing_rate(tpn_e_spike, width=1000.0)
    rate2 = bp.measure.firing_rate(tpn_o_spike, width=1000.0)

    display_bin_steps = int(10 / dt_sim)
    baseline_slice = slice(0 * display_bin_steps, 1500 * display_bin_steps)
    signal_slice = slice(1500 * display_bin_steps, 3000 * display_bin_steps)

    tpn_e_signal = _as_float(rate1[signal_slice].sum())
    tpn_e_baseline = _as_float(rate1[baseline_slice].sum())
    tpn_o_signal = _as_float(rate2[signal_slice].sum())
    tpn_o_baseline = _as_float(rate2[baseline_slice].sum())
    tpn_e_snr, tpn_e_denominator, tpn_e_floor_applied = snr_ratio(
        tpn_e_signal,
        tpn_e_baseline,
        noise_floor_auc=noise_floor_auc,
    )
    tpn_o_snr, tpn_o_denominator, tpn_o_floor_applied = snr_ratio(
        tpn_o_signal,
        tpn_o_baseline,
        noise_floor_auc=noise_floor_auc,
    )

    return {
        "tpn_e_signal": tpn_e_signal,
        "tpn_e_baseline": tpn_e_baseline,
        "tpn_e_denominator_used": tpn_e_denominator,
        "tpn_o_signal": tpn_o_signal,
        "tpn_o_baseline": tpn_o_baseline,
        "tpn_o_denominator_used": tpn_o_denominator,
        "snr_noise_floor_auc": float(noise_floor_auc),
        "tpn_e_noise_floor_applied": tpn_e_floor_applied,
        "tpn_o_noise_floor_applied": tpn_o_floor_applied,
        "tpn_e_snr": tpn_e_snr,
        "tpn_o_snr": tpn_o_snr,
    }


def run_five_ht_task(
    *,
    neuron_number_csv: Path,
    connection_csv: Path,
    input_excel: Path,
    input_sheet: str = "Sheet1",
    threshold_profile: str,
    seed: int | None = None,
    **model_parameters: float,
) -> dict[str, float]:
    """Run the Figure 4/S6 BMD task with an explicit categorical 5-HT profile."""
    tpn_o_spike, tpn_e_spike, dt_sim = run_spike_simulation(
        neuron_number_csv=neuron_number_csv,
        connection_csv=connection_csv,
        input_excel=input_excel,
        input_sheet=input_sheet,
        conn_round_decimals=None,
        sim_duration=60000,
        dt_sim=DEFAULT_DT_SIM,
        calcium_response_lead_ms=0,
        seed=seed,
        threshold_profile=threshold_profile,
        **model_parameters,
    )
    rate_e = bp.measure.firing_rate(tpn_e_spike, width=1000.0)
    rate_o = bp.measure.firing_rate(tpn_o_spike, width=1000.0)
    start = int(30000 / dt_sim)
    end = start + int(15000 / dt_sim)
    analysis_slice = slice(start, end)
    tpn_e_auc = _as_float(rate_e[analysis_slice].sum())
    tpn_o_auc = _as_float(rate_o[analysis_slice].sum())
    return {
        "tpn_e_auc": tpn_e_auc,
        "tpn_o_auc": tpn_o_auc,
        "preference_index": pathway_preference_index(tpn_e_auc, tpn_o_auc),
    }
