"""LS / LMMSE / neural channel estimation in a custom OFDM simulator. Uses CUDA if available.
Experiment 1 (dense pilots) and Experiment 2 (sparse pilots) are separate runs, saved separately.
Usage: python ofdm_ce.py --scenario dense|sparse --minutes 30 --seeds 3
"""
import torch, numpy as np, time, json, argparse, math, os
ap = argparse.ArgumentParser()
ap.add_argument("--scenario", choices=["dense", "sparse"], default="dense")
ap.add_argument("--minutes", type=float, default=30)    # training budget per model (CE net, joint net)
ap.add_argument("--seeds", type=int, default=3)         # independent evaluation seeds
ap.add_argument("--eval-reps", type=int, default=30)
ap.add_argument("--out", default="results")
a = ap.parse_args()
OUT = f"{a.out}/{a.scenario}"; os.makedirs(OUT, exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "(CPU only)", flush=True)
K, T, N = 72, 14, 128; TS = 1/30e3*1.07
if a.scenario == "dense":   # pilots fill whole OFDM symbols 2 and 11
    PSYM = [2, 11]; PSUB = torch.arange(K)
else:                       # ONE pilot symbol (2), only every 4th subcarrier: 18 pilots per slot
    PSYM = [2]; PSUB = torch.arange(0, K, 4)
PM = torch.zeros(K, T, dtype=torch.bool)
for t in PSYM: PM[PSUB, t] = True
PM, DM = PM.to(dev), (~PM).to(dev); PSUB = PSUB.to(dev)
def channel(B):
    L = 6
    dl = torch.randint(0, 16, (B, L), device=dev).float()
    pw = torch.exp(-dl/5.0); pw = pw/pw.sum(1, keepdim=True)
    g = (torch.randn(B, L, device=dev)+1j*torch.randn(B, L, device=dev))/2**.5*pw.sqrt()
    fd = torch.rand(B, 1, device=dev)*1500*torch.cos(torch.rand(B, L, device=dev)*6.2832)
    k = torch.arange(K, device=dev).float(); t = torch.arange(T, device=dev).float()
    return torch.einsum('bl,blk,blt->bkt', g, torch.exp(-2j*np.pi*k[None, None]*dl[:, :, None]/N),
                        torch.exp(2j*np.pi*fd[:, :, None]*t[None, None]*TS))
QAM = torch.tensor([-3, -1, 3, 1.], device=dev)/10**.5
def mod(b): return QAM[(b[..., 0]*2+b[..., 1]).long()]+1j*QAM[(b[..., 2]*2+b[..., 3]).long()]
def demod(x):
    f = lambda v: ((v > 0).float(), (v.abs() < 2/10**.5).float())
    r0, r1 = f(x.real); i0, i1 = f(x.imag); return torch.stack([r0, r1, i0, i1], -1)
def sim(B, snr):
    H = channel(B); bits = torch.randint(0, 2, (B, K, T, 4), device=dev).float()
    X = mod(bits); X = torch.where(PM[None], torch.ones_like(X), X)           # pilots = 1
    s2 = 10**(-snr/10) if torch.is_tensor(snr) else torch.full((B,), 10**(-snr/10), device=dev)
    n = (torch.randn(B, K, T, device=dev)+1j*torch.randn(B, K, T, device=dev))/2**.5*s2.sqrt()[:, None, None]
    return H, bits, H*X+n, s2
# ---- classic estimators (frequency step, then time step) ----
P = len(PSUB); kk = torch.arange(K, device=dev).float(); ps = PSUB.float()
IF = torch.zeros(K, P, device=dev)                                            # linear frequency interpolation matrix
for k in range(K):
    j = int(torch.clamp(torch.searchsorted(ps, torch.tensor(float(k), device=dev), right=True)-1, 0, P-1))
    if P == 1 or k <= ps[0] or k >= ps[-1]: IF[k, min(j, P-1)] = 1
    else: w = (k-ps[j])/(ps[j+1]-ps[j]); IF[k, j] = 1-w; IF[k, j+1] = w
WT = ((torch.arange(T, device=dev).float()-PSYM[0])/(PSYM[1]-PSYM[0])) if len(PSYM) == 2 else None
def time_step(Hf):   # Hf: B,K,S
    if WT is None: return Hf[:, :, :1].expand(-1, -1, T)                      # one pilot symbol: hold in time
    return Hf[:, :, :1]*(1-WT)+Hf[:, :, 1:]*WT
def pilots(Y): return Y[:, PSUB][:, :, PSYM]                                  # B,P,S (pilot value is 1)
def ls_interp(Y): return time_step(torch.einsum('kp,bps->bks', IF.to(torch.cfloat), pilots(Y)))
Hc = torch.cat([channel(5000) for _ in range(4)]); R = torch.einsum('bkt,bjt->kj', Hc, Hc.conj())/(Hc.shape[0]*T)
def lmmse(Y, s2):
    Rpp = R[PSUB][:, PSUB]; Rkp = R[:, PSUB]; I = torch.eye(P, dtype=torch.cfloat, device=dev)
    Wf = Rkp[None]@torch.linalg.inv(Rpp[None]+s2[:, None, None]*I)            # B,K,P
    return time_step(Wf@pilots(Y))
# ---- neural nets ----
class CE(torch.nn.Module):    # refines the LS estimate
    def __init__(s, c=64):
        super().__init__(); L = [torch.nn.Conv2d(3, c, 3, padding=1), torch.nn.ReLU()]
        for d in [2, 4, 1, 2, 4, 1]: L += [torch.nn.Conv2d(c, c, 3, padding=d, dilation=d), torch.nn.ReLU()]
        s.f = torch.nn.Sequential(*L, torch.nn.Conv2d(c, 2, 3, padding=1))
    def forward(s, Hl, s2):
        x = torch.stack([Hl.real, Hl.imag, torch.log10(s2)[:, None, None].expand_as(Hl.real)], 1)
        d = s.f(x); return Hl+(d[:, 0]+1j*d[:, 1])
class JD(torch.nn.Module):    # joint estimation+detection: raw received grid -> bit logits
    def __init__(s, c=96):
        super().__init__(); L = [torch.nn.Conv2d(8, c, 3, padding=1), torch.nn.ReLU()]
        for d in [1, 2, 4, 1, 2, 4, 1, 2]: L += [torch.nn.Conv2d(c, c, 3, padding=d, dilation=d), torch.nn.ReLU()]
        s.f = torch.nn.Sequential(*L, torch.nn.Conv2d(c, 4, 3, padding=1))
    def forward(s, Y, Hl, s2):
        sn = torch.log10(s2)[:, None, None].expand_as(Y.real)
        x = torch.stack([Y.real, Y.imag, Hl.real, Hl.imag, Hl.abs(), sn, PM[None].float().expand_as(sn), torch.zeros_like(sn)], 1)
        return s.f(x).permute(0, 2, 3, 1)
def eq_ber(Y, Hh, bits, s2):
    q = Hh.abs()**2; xh = Y*Hh.conj()/(q+s2[:, None, None]); xh = xh/(q/(q+s2[:, None, None])).clamp(min=1e-6)
    return (demod(xh) != bits)[:, DM].float().mean().item()
def train(model, step_fn, minutes, lr, B=128):
    opt = torch.optim.Adam(model.parameters(), lr); t0 = time.time(); tot = minutes*60; i = 0
    while time.time()-t0 < tot:
        frac = (time.time()-t0)/tot
        for g in opt.param_groups: g['lr'] = lr*0.5*(1+math.cos(math.pi*frac))   # cosine decay
        snr = torch.rand(B, device=dev)*30-5; H, bits, Y, s2 = sim(B, snr)
        loss = step_fn(model, H, bits, Y, s2); opt.zero_grad(); loss.backward(); opt.step(); i += 1
        if i % 200 == 0: print(f"{type(model).__name__} step {i} loss {loss.item():.4f} t={time.time()-t0:.0f}s", flush=True)
    print(f"{type(model).__name__} done: {i} steps", flush=True)
ce, jd = CE().to(dev), JD().to(dev)
def f_ce(m, H, b, Y, s2): return ((m(ls_interp(Y), s2)-H).abs()**2).mean()/(H.abs()**2).mean()
def f_jd(m, H, b, Y, s2):
    lg = m(Y, ls_interp(Y), s2); return torch.nn.functional.binary_cross_entropy_with_logits(lg[:, DM], b[:, DM])
train(ce, f_ce, a.minutes, 2e-3); train(jd, f_jd, a.minutes, 1e-3)
torch.save(ce.state_dict(), f"{OUT}/ce.pt"); torch.save(jd.state_dict(), f"{OUT}/jd.pt")
ce.eval(); jd.eval(); snrs = list(range(0, 31, 3)); names = ["LS+interp", "LMMSE", "CNN estimator", "Joint CNN", "Perfect CSI"]
allres = []; lat = {}
for seed in range(a.seeds):
    torch.manual_seed(1000+seed); r = {n: [] for n in names}
    with torch.no_grad():
        for sn in snrs:
            acc = {n: 0 for n in names}
            for _ in range(a.eval_reps):
                H, bits, Y, s2 = sim(200, sn); Hl = ls_interp(Y)
                for n, Hh in [("LS+interp", Hl), ("LMMSE", lmmse(Y, s2)), ("CNN estimator", ce(Hl, s2)), ("Perfect CSI", H)]:
                    acc[n] += eq_ber(Y, Hh, bits, s2)/a.eval_reps
                acc["Joint CNN"] += ((jd(Y, Hl, s2) > 0).float() != bits)[:, DM].float().mean().item()/a.eval_reps
            for n in names: r[n].append(acc[n])
    allres.append(r); print("seed", seed, "BER at 12/15/18 dB:", {n: [round(x, 4) for x in r[n][4:7]] for n in names}, flush=True)
with torch.no_grad():   # latency, one slot
    H, bits, Y, s2 = sim(1, 15); Hl = ls_interp(Y)
    def tm(f, n=200):
        f(); ts = []
        for _ in range(n):
            if dev.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter(); f()
            if dev.type == "cuda": torch.cuda.synchronize()
            ts.append((time.perf_counter()-t0)*1e3)
        return [round(float(np.percentile(ts, 50)), 3), round(float(np.percentile(ts, 95)), 3)]
    lat = {"LMMSE": tm(lambda: lmmse(Y, s2)), "CNN estimator": tm(lambda: ce(Hl, s2)), "Joint CNN": tm(lambda: jd(Y, Hl, s2))}
def snr_at(b, t):
    b = np.maximum(np.array(b), 1e-9)
    return float(np.interp(np.log10(t), np.log10(b)[::-1], np.array(snrs)[::-1])) if b.min() < t < b.max() else float("nan")
summary = {"scenario": a.scenario, "device": str(dev), "latency_ms_p50_p95_batch1": lat}
summary['mean_ber_by_snr_db'] = {n: {str(q): round(float(np.mean([r[n][i] for r in allres])), 5) for i, q in enumerate(snrs)} for n in names}
for t in (0.15, 0.1, 0.05):
    per = {n: [snr_at(r[n], t) for r in allres] for n in names}
    summary[f"snr_db_needed_for_ber_{t}_mean_std"] = {n: [round(float(np.mean(v)), 2), round(float(np.std(v)), 2)] for n, v in per.items()}
    summary[f"gain_db_vs_lmmse_at_ber_{t}"] = {n: round(float(np.mean(per['LMMSE'])-np.mean(per[n])), 2) for n in names}
json.dump(dict(snrs=snrs, runs=allres, summary=summary), open(f"{OUT}/results.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.figure(figsize=(6.5, 4.5))
for n in names: plt.semilogy(snrs, np.mean([r[n] for r in allres], 0), "o-", label=n)
plt.xlabel("SNR (dB)"); plt.ylabel("Uncoded BER (16-QAM)"); plt.title(f"{a.scenario} pilots"); plt.grid(True, which="both", alpha=.3); plt.legend()
plt.tight_layout(); plt.savefig(f"{OUT}/ber_plot.png", dpi=130)
