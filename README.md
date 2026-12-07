# ofdm-neural-channel-estimation

Neural channel estimation versus classic LS and LMMSE in a custom OFDM link simulator, written in PyTorch. Inspired by NVIDIA's open neural-receiver tutorials (Sionna); it does not use Sionna or any NVIDIA 6G program software. Trained on a personal laptop (HP Victus, RTX 4050).

## Setup
72 subcarriers x 14 OFDM symbols, 16-QAM, 6-tap multipath with Doppler up to 1.5 kHz, MMSE equalizer, uncoded bit error rate (BER). 3 evaluation seeds.
Compared: LS + interpolation, LMMSE (known channel statistics), a CNN channel estimator, a joint estimation+detection CNN, and a perfect-CSI bound (the ceiling for any estimator).

## Results
Trained on a personal laptop GPU (HP Victus, RTX 4050), 12 minutes per model per scenario, 3 evaluation seeds. Raw numbers: `results/*/results.json`. Plots: `results/dense/ber_plot.png`, `results/sparse/ber_plot.png`.

### Experiment 1: dense pilots (two full pilot symbols)
SNR needed for the same BER, and gain versus LMMSE (positive = better):

| Method | SNR for BER 0.1 | Gain | SNR for BER 0.05 | Gain |
|---|---|---|---|---|
| LS + interpolation | 15.36 dB | -1.97 dB | 22.12 dB | -1.89 dB |
| LMMSE (baseline) | 13.39 dB | 0 | 20.24 dB | 0 |
| CNN channel estimator | 12.67 dB | +0.72 dB | 18.14 dB | +2.09 dB |
| Joint estimation+detection CNN | 13.04 dB | +0.35 dB | 18.76 dB | +1.47 dB |
| Perfect channel knowledge (ceiling) | 11.17 dB | +2.22 dB | 15.18 dB | +5.06 dB |

The CNN estimator closes about a third of the gap to the ceiling at BER 0.1 and about 40 percent at BER 0.05. An earlier, smaller model trained for a few minutes on CPU gained only about 0.2 to 0.5 dB.

### Experiment 2: sparse pilots (one pilot symbol, every 4th subcarrier)
A harder case where interpolation is weak. Mean BER:

| SNR | LS | LMMSE | CNN estimator | Joint CNN | Perfect CSI |
|---|---|---|---|---|---|
| 12 dB | 0.252 | 0.235 | 0.248 | 0.184 | 0.088 |
| 15 dB | 0.229 | 0.212 | 0.225 | 0.149 | 0.052 |
| 24 dB | 0.199 | 0.179 | 0.193 | 0.102 | 0.008 |
| 30 dB | 0.195 | 0.175 | 0.188 | 0.097 | 0.002 |

- LMMSE flattens out near BER 0.175: one pilot symbol cannot track the channel through the slot.
- Only the joint CNN breaks through (BER 0.15 at 14.9 dB, 0.1 at 25.7 dB). LMMSE never reaches BER 0.15 in the tested range, so a dB gain against it is not defined and BER is reported instead.
- The estimator-only CNN is worse than LMMSE here. The gain comes from letting the network use the data symbols, not from better pilot interpolation.
- Even the joint CNN is far from perfect channel knowledge.

### Latency per slot (batch 1, RTX 4050, p50 / p95 in ms)
Dense: LMMSE 0.77 / 1.34, CNN estimator 0.72 / 1.44, joint CNN 0.85 / 1.90. Sparse: LMMSE 1.26 / 2.17, CNN estimator 1.04 / 2.21, joint CNN 1.13 / 2.47. These are Python/PyTorch timings, not optimized deployment numbers.

## Limits
Simplified channel model (not 3GPP), uncoded BER, no MIMO, simulation only, no hardware. The joint model learns the statistics of this simulator and has not been tested on other channels. The sparse-pilot gain depends on that scenario being hard for the classic baselines. Do not read any number here as a result for real networks.

## Run
```
./run.sh        # CUDA GPU used automatically; about 50 min on an RTX 4050
```
Code: `ofdm_ce.py`. Plots and raw numbers: `results/`.
