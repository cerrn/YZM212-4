import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import emcee
import corner
import json

# ─────────────────────────────────────────────
# 1. VERİ OLUŞTURMA (Sentetik Gözlem)
# ─────────────────────────────────────────────
true_mu    = 150.0   # Gerçek parlaklık
true_sigma = 10.0    # Gözlem hatası (standart sapma)
n_obs      = 50      # Gözlem sayısı

np.random.seed(42)
data = true_mu + true_sigma * np.random.randn(n_obs)

# ─────────────────────────────────────────────
# 2. BAYESYEN FONKSİYONLAR
# ─────────────────────────────────────────────
def log_likelihood(theta, data):
    mu, sigma = theta
    if sigma <= 0:
        return -np.inf
    return -0.5 * np.sum(((data - mu) / sigma)**2 + np.log(2 * np.pi * sigma**2))

def log_prior(theta):
    mu, sigma = theta
    if 0 < mu < 300 and 0 < sigma < 50:
        return 0.0
    return -np.inf

def log_probability(theta, data):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood(theta, data)

# ─────────────────────────────────────────────
# 3. MCMC ÖRNEKLEYİCİ
# ─────────────────────────────────────────────
initial   = np.array([140.0, 5.0])
n_walkers = 32
pos = initial + 1e-4 * np.random.randn(n_walkers, 2)

sampler = emcee.EnsembleSampler(n_walkers, 2, log_probability, args=(data,))
sampler.run_mcmc(pos, 2000, progress=True)

flat_samples = sampler.get_chain(discard=500, thin=15, flat=True)

# ─────────────────────────────────────────────
# 4. SONUÇLARIN HESAPLANMASI
# ─────────────────────────────────────────────
mu_samples    = flat_samples[:, 0]
sigma_samples = flat_samples[:, 1]

mu_median    = np.median(mu_samples)
sigma_median = np.median(sigma_samples)

mu_lo, mu_hi       = np.percentile(mu_samples,    [16, 84])
sigma_lo, sigma_hi = np.percentile(sigma_samples, [16, 84])

mu_err    = (mu_hi - mu_lo) / 2
sigma_err = (sigma_hi - sigma_lo) / 2

mu_abs_err    = abs(mu_median - true_mu)
sigma_abs_err = abs(sigma_median - true_sigma)

print("\n" + "="*55)
print("  MCMC SONUÇLARI – PARAMETRE TAHMİNLERİ")
print("="*55)
print(f"  μ  → Median: {mu_median:.4f}  |  Belirsizlik: ±{mu_err:.4f}")
print(f"       %16: {mu_lo:.4f}   |  %84: {mu_hi:.4f}")
print(f"       Gerçek: {true_mu}  |  Mutlak Hata: {mu_abs_err:.4f}")
print("-"*55)
print(f"  σ  → Median: {sigma_median:.4f}  |  Belirsizlik: ±{sigma_err:.4f}")
print(f"       %16: {sigma_lo:.4f}   |  %84: {sigma_hi:.4f}")
print(f"       Gerçek: {true_sigma}  |  Mutlak Hata: {sigma_abs_err:.4f}")
print("="*55)

# JSON olarak kaydet (rapor için)
results = {
    "mu_median": round(mu_median, 4),
    "mu_lo": round(mu_lo, 4),
    "mu_hi": round(mu_hi, 4),
    "mu_err": round(mu_err, 4),
    "mu_abs_err": round(mu_abs_err, 4),
    "sigma_median": round(sigma_median, 4),
    "sigma_lo": round(sigma_lo, 4),
    "sigma_hi": round(sigma_hi, 4),
    "sigma_err": round(sigma_err, 4),
    "sigma_abs_err": round(sigma_abs_err, 4),
}
with open("/home/claude/results.json", "w") as f:
    json.dump(results, f, indent=2)

# ─────────────────────────────────────────────
# 5. GRAFİKLER
# ─────────────────────────────────────────────

# 5a. Corner Plot
fig_corner = corner.corner(
    flat_samples,
    labels=[r"$\mu$ (Parlaklık)", r"$\sigma$ (Hata)"],
    truths=[true_mu, true_sigma],
    quantiles=[0.16, 0.5, 0.84],
    show_titles=True,
    title_kwargs={"fontsize": 13},
    truth_color="#e74c3c",
    color="#2c3e50",
)
fig_corner.suptitle("Corner Plot – Posterior Dağılımı", fontsize=15, y=1.02, fontweight='bold')
fig_corner.savefig("/home/claude/corner_plot.png", dpi=150, bbox_inches="tight")
plt.close(fig_corner)
print("corner_plot.png kaydedildi.")

# 5b. Trace Plot
fig_trace, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
chain = sampler.get_chain()
labels = [r"$\mu$ (Parlaklık)", r"$\sigma$ (Hata)"]
truths = [true_mu, true_sigma]
colors = ["#2980b9", "#27ae60"]
for i, ax in enumerate(axes):
    ax.plot(chain[:, :, i], color=colors[i], alpha=0.3, lw=0.7)
    ax.axhline(truths[i], color="#e74c3c", lw=1.5, ls="--", label=f"Gerçek = {truths[i]}")
    ax.set_ylabel(labels[i], fontsize=11)
    ax.axvline(500, color="gray", lw=1, ls=":", label="Burn-in sınırı")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.2)
axes[-1].set_xlabel("MCMC Adımı", fontsize=11)
fig_trace.suptitle("Trace Plot – Walker Yörüngeleri", fontsize=14, fontweight='bold')
fig_trace.tight_layout()
fig_trace.savefig("/home/claude/trace_plot.png", dpi=150, bbox_inches="tight")
plt.close(fig_trace)
print("trace_plot.png kaydedildi.")

# 5c. Posterior Histogramlar
fig_hist, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.hist(mu_samples, bins=50, color="#2980b9", alpha=0.8, density=True)
ax1.axvline(mu_median, color="#e74c3c", lw=2, label=f"Median = {mu_median:.3f}")
ax1.axvline(true_mu, color="black", lw=2, ls="--", label=f"Gerçek = {true_mu}")
ax1.axvspan(mu_lo, mu_hi, alpha=0.2, color="#2980b9", label=f"%68 CI: [{mu_lo:.2f}, {mu_hi:.2f}]")
ax1.set_xlabel(r"$\mu$ (Parlaklık)", fontsize=12)
ax1.set_ylabel("Olasılık Yoğunluğu", fontsize=11)
ax1.set_title(r"Posterior: $\mu$", fontsize=13, fontweight='bold')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.2)

ax2.hist(sigma_samples, bins=50, color="#27ae60", alpha=0.8, density=True)
ax2.axvline(sigma_median, color="#e74c3c", lw=2, label=f"Median = {sigma_median:.3f}")
ax2.axvline(true_sigma, color="black", lw=2, ls="--", label=f"Gerçek = {true_sigma}")
ax2.axvspan(sigma_lo, sigma_hi, alpha=0.2, color="#27ae60", label=f"%68 CI: [{sigma_lo:.2f}, {sigma_hi:.2f}]")
ax2.set_xlabel(r"$\sigma$ (Hata)", fontsize=12)
ax2.set_ylabel("Olasılık Yoğunluğu", fontsize=11)
ax2.set_title(r"Posterior: $\sigma$", fontsize=13, fontweight='bold')
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.2)

fig_hist.suptitle("Posterior Dağılım Histogramları", fontsize=14, fontweight='bold')
fig_hist.tight_layout()
fig_hist.savefig("/home/claude/posterior_histograms.png", dpi=150, bbox_inches="tight")
plt.close(fig_hist)
print("posterior_histograms.png kaydedildi.")

# 5d. Gözlem Verisi Grafiği
fig_data, ax = plt.subplots(figsize=(10, 4))
ax.scatter(range(n_obs), data, color="#2c3e50", s=20, alpha=0.7, label="Gözlemler")
ax.axhline(true_mu, color="#e74c3c", lw=2, ls="--", label=f"Gerçek μ = {true_mu}")
ax.axhline(mu_median, color="#2980b9", lw=2, label=f"Tahmin μ = {mu_median:.3f}")
ax.fill_between(range(n_obs),
                true_mu - true_sigma, true_mu + true_sigma,
                alpha=0.15, color="#e74c3c", label=f"±σ (gerçek = {true_sigma})")
ax.set_xlabel("Gözlem İndeksi", fontsize=11)
ax.set_ylabel("Parlaklık", fontsize=11)
ax.set_title("Sentetik Gözlem Verisi", fontsize=13, fontweight='bold')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.2)
fig_data.tight_layout()
fig_data.savefig("/home/claude/observation_data.png", dpi=150, bbox_inches="tight")
plt.close(fig_data)
print("observation_data.png kaydedildi.")

print("\nTüm grafikler başarıyla oluşturuldu.")
