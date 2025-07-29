import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.backends.backend_pdf import PdfPages

plt.rc("font", family="serif", size=22)
plt.rc("axes", titlesize="medium")
plt.rc("text.latex", preamble=r"\usepackage{amsmath}")
plt.rc("text", usetex=True)

colors = ["#0000cc", "#b40000"]


class Plots:
    def __init__(self, preds, truth, sigma2s_syst, sigma2s_stat, sigma2s_tot, doc, params, label="test"):
        self.doc = doc
        self.params = params
        self.label = label
        self.true_amps = truth
        self.pred_amps = preds
        self.sigmas_syst = np.sqrt(sigma2s_syst)
        self.sigmas_stat = np.sqrt(sigma2s_stat)
        self.sigmas_tot = np.sqrt(sigma2s_tot)
        self.n_rep = self.params.get("plot_n_reps", 50)

    def plot_amplitudes(
        self,
    ):
        bins = np.logspace(-9, -3, 21)
        values, true_test_bin = [], []
        pred_reps = []
        for _ in range(self.n_rep):
            error = np.random.normal(loc=0.0, scale=self.sigmas_tot, size=self.pred_amps.shape)
            data_rep = error + self.pred_amps
            pred_reps.append(data_rep)
        pred_reps = np.stack(pred_reps, 0)
        print("shape of data w/ replicas: ", pred_reps.shape)

        # get hist values
        for i in range(len(pred_reps)):
            hist, bin_edges = np.histogram(pred_reps[i], bins=bins)
            # normalize by the number of amps
            hist = hist.astype("float") / hist.sum()
            values.append(hist)
        bin_center = (bin_edges[:-1] + bin_edges[1:]) / 2
        values = np.stack(values, axis=1)
        mean_hist = np.mean(values, axis=1)
        std_hist = np.std(values, axis=1)
        true_hist, bin_edges = np.histogram(self.true_amps, bins=bins)
        true_hist = true_hist.astype("float") / true_hist.sum()
        pred_ens_hist, bin_edges = np.histogram(self.pred_amps, bins=bins)
        pred_ens_hist = pred_ens_hist.astype("float") / pred_ens_hist.sum()

        delta_amp = (self.true_amps / self.pred_amps) - 1
        t_syst = (self.pred_amps - self.true_amps) / (self.sigmas_syst + 1e-20)
        t_stat = (self.pred_amps - self.true_amps) / (self.sigmas_stat + 1e-20)
        t_tot = (self.pred_amps - self.true_amps) / (self.sigmas_tot + 1e-20)

        with PdfPages(self.doc.basedir + f"/hist_{self.label}_amps.pdf") as pdf:

            fig, ax = plt.subplots(
                3, 1, figsize=[7, 7], sharex=True, gridspec_kw={"height_ratios": (4, 1, 1), "hspace": 0.0}
            )
            # add ratio plot for test/true
            ax[0].step(bin_edges[:-1], pred_ens_hist, where="post", label="pred")
            ax[0].step(bin_edges[:-1], true_hist, where="post", label="true", color="C3")
            ax[0].step(bin_edges[:-1], mean_hist, where="post", label="mean", color="C1")
            ax[0].fill_between(
                bin_edges[:-1], mean_hist + std_hist, mean_hist - std_hist, step="post", alpha=0.3, color="C1"
            )

            ax[0].set_yscale("log")
            ax[0].set_xscale("log")
            # ax1.set_xlabel( "truth amplitudes" )
            ax[0].set_ylabel("normalized counts")
            ax[0].legend()

            ax[1].set_ylabel(r"$\frac{\text{Model}}{\text{Truth}}$")
            ax[1].set_ylim(0.7, 1.3)
            ax[1].get_xticklabels()

            ratio = mean_hist / true_hist
            ratio_isnan = np.isnan(ratio)
            ratio[ratio_isnan] = 1.0
            delta = np.fabs(ratio - 1) * 100

            ax[1].fill_between(
                bin_edges[:-1],
                ((mean_hist - std_hist) / (true_hist)),
                ((mean_hist + std_hist) / (true_hist)),
                step="post",
                alpha=0.3,
                color="tab:orange",
            )
            ax[1].step(bin_edges[:-1], (mean_hist / (true_hist + 1e-10)), color="tab:orange", where="post")
            ax[1].axhline(y=1.0, color="black", linestyle="-")
            ax[1].axhline(y=1.2, color="tab:gray", linestyle="--")
            ax[1].axhline(y=0.8, color="tab:gray", linestyle="--")

            ax[2].set_ylabel(r"$\delta [\%]$")
            ax[2].set_xlabel("truth amplitudes")
            ax[2].set_ylim((0.05, 50))
            ax[2].set_yscale("log")
            ax[2].set_yticks([0.1, 1.0, 10.0])
            ax[2].set_yticklabels([r"$0.1$", r"$1.0$", "$10.0$"])
            ax[2].set_yticks(
                [
                    0.2,
                    0.3,
                    0.4,
                    0.5,
                    0.6,
                    0.7,
                    0.8,
                    0.9,
                    2.0,
                    3.0,
                    4.0,
                    5.0,
                    6.0,
                    7.0,
                    8.0,
                    9.0,
                    20.0,
                    30.0,
                    40.0,
                ],
                minor=True,
            )

            ax[2].axhline(y=1.0, linewidth=0.5, linestyle="--", color="grey")

            ax[2].errorbar(bin_center, delta, color="k", linewidth=1.0, fmt=".", capsize=2)

            fig.tight_layout(pad=0.0, w_pad=0.0, h_pad=0.0, rect=(0.02, 0.02, 0.98, 0.98))
            pdf.savefig(fig)
            plt.close()

            # comparison delta
            bins = np.linspace(np.quantile(delta_amp, 0.05), np.quantile(delta_amp, 0.95), 51)
            fig, axs = plt.subplots(1, 1, figsize=(7, 5))
            axs.hist(delta_amp, histtype="step", bins=bins, range=(-0.2, 0.2), density=True, label=self.label)
            # axs.set_yscale( 'log' )
            axs.set_xlabel("$\\Delta$")
            axs.set_ylabel("normalized counts")
            axs.legend()
            fig.tight_layout(pad=0.0, w_pad=0.0, h_pad=0.0, rect=(0.02, 0.02, 0.98, 0.98))
            pdf.savefig(fig)
            plt.close()

            # get standard gaussian
            q = np.linspace(-3, 3, 51)
            gauss_norm = stats.norm.pdf(q, 0, 1)

            # comparison syst pull
            fig, axs = plt.subplots(1, 1, figsize=(7, 5))
            axs.hist(t_syst, histtype="step", bins=20, range=(-3.0, 3.0), density=True, label=self.label)
            axs.plot(q, gauss_norm, c="k", lw=1, label="$\\mathcal{{N}}$(0,1)")

            axs.set_xlabel("$t_{\\text{syst}}$")
            axs.set_ylabel("normalized counts")

            axs.legend()

            fig.tight_layout(pad=0.0, w_pad=0.0, h_pad=0.0, rect=(0.02, 0.02, 0.98, 0.98))
            pdf.savefig(fig)
            plt.close()

            # comparison stat pull
            fig, axs = plt.subplots(1, 1, figsize=(7, 5))
            axs.hist(t_stat, histtype="step", bins=20, range=(-10.0, 10.0), density=True, label=self.label)
            axs.plot(q, gauss_norm, c="k", lw=1, label="$\\mathcal{{N}}$(0,1)")

            axs.set_xlabel("$t_{\\text{stat}}$")
            axs.set_ylabel("normalized counts")

            axs.legend()

            fig.tight_layout(pad=0.0, w_pad=0.0, h_pad=0.0, rect=(0.02, 0.02, 0.98, 0.98))
            pdf.savefig(fig)
            plt.close()

            # comparison tot pull
            fig, axs = plt.subplots(1, 1, figsize=(7, 5))
            axs.hist(t_tot, histtype="step", bins=20, range=(-3.0, 3.0), density=True, label=self.label)
            axs.plot(q, gauss_norm, c="k", lw=1, label="$\\mathcal{{N}}$(0,1)")

            axs.set_xlabel("$t_{\\text{tot}}$")
            axs.set_ylabel("normalized counts")

            axs.legend()

            fig.tight_layout(pad=0.0, w_pad=0.0, h_pad=0.0, rect=(0.02, 0.02, 0.98, 0.98))
            pdf.savefig(fig)
            plt.close()

            # correlation sigma_syst and sigma_stat
            fig, axs = plt.subplots(1, 1, figsize=(7, 5))
            bins = np.logspace(-11, -6, 50)
            h = axs.hist2d(self.sigmas_stat, self.sigmas_syst, bins=bins, density=True)
            fig.colorbar(h[3], ax=axs, label="Density")

            axs.set_xlabel("$\\sigma_{stat}$")
            axs.set_ylabel("$\\sigma_{syst}$")

            axs.set_yscale("log")
            axs.set_xscale("log")

            fig.tight_layout(pad=0.0, w_pad=0.0, h_pad=0.0, rect=(0.02, 0.02, 0.98, 0.98))
            pdf.savefig(fig)
            plt.close()
