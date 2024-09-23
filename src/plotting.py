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
    def __init__(self, preds, truth, sigma2s_syst, sigma2s_stat,
                 sigma2s_tot, doc, params):
        self.true_amps = truth
        self.pred_amps = preds
        self.sigmas_syst = np.sqrt(sigma2s_syst)
        self.sigmas_stat = np.sqrt(sigma2s_stat)
        self.sigmas_tot = np.sqrt(sigma2s_tot)
        self.n_rep = self.params.get("plot_n_reps", 50)
        self.doc = doc
        self.params = params

    def plot_amplitudes(self,):
        bins=np.logspace(-9, -3, 21)
        values, true_test_bin = [], []
        pred_reps =[]
        for _ in range(self.n_rep):
            error = np.random.normal(loc=0.0, scale=self.sigmas_tot, size=self.pred_amps.shape)
            data_rep = error + self.pred_amps
            pred_reps.append(data_rep)
        pred_reps = np.stack(pred_reps, 0)
        print("shape of data w/ replicas: ", pred_reps.shape)

        # get hist values
        for i in range(pred_reps.shape[1]):
            hist, bin_edges = np.histogram(pred_reps[i], bins=bins)
            values.append(hist)
        bin_center = (bin_edges[:-1] + bin_edges[1:]) / 2
        #values = np.stack(values, axis=1)
        mean_hist = hist
        #mean_hist = np.mean(values, axis=1)
        #std_hist = np.std(values, axis=1)
        true_hist_test, bin_edges = np.histogram(true_test, bins=bins)

        delta = (true_test/preds_test) - 1
        t_syst = (self.pred_amps - true_test)/(self.sigma_syst + 1e-10)
        t_stat = (self.pred_amps - true_test)/(self.sigma_stat + 1e-10)
        t_tot = (self.pred_amps - true_test)/(self.sigma_tot + 1e-10)
        
        with PdfPages(self.doc.basedir+f'/hist_{self.label}_amps.pdf') as pdf:
        
            fig, ax = plt.subplots(3,1,figsize=[7,7], sharex=True, gridspec_kw={'height_ratios':(4,1,1), "hspace": 0.0})
            # add ratio plot for test/true
            ax[0].hist(preds_test, histtype='step', bins=bins, label='pred' )
            ax[0].hist(true_test, histtype='step', bins=bins, label='true', color='C3')
            ax[0].step(bin_edges[:-1], mean_hist, where='post', label="mean", color='C1')
            #ax[0].fill_between(bin_edges[:-1], mean_hist+std_hist, mean_hist-std_hist, step="post", alpha=.3, color='C1')


            ax[0].set_yscale( 'log' )
            ax[0].set_xscale( 'log' )
            # ax1.set_xlabel( "truth amplitudes" )
            ax[0].set_ylabel( "number of events" )
            ax[0].legend()

            ax[1].set_ylabel(r'$\frac{\text{Model}}{\textsc{Truth}}$')
            ax[1].set_ylim(.7,1.3)
            ax[1].get_xticklabels()

            ratio = mean_hist/true_hist_test
            ratio_isnan = np.isnan(ratio)
            ratio[ratio_isnan] = 1.
            delta = np.fabs(ratio - 1)*100

            #ax[1].fill_between(bin_edges[:-1], ((mean_hist-std_hist)/(true_hist_test)), ((mean_hist+std_hist)/(true_hist_test)), step='post',alpha=.3, color='tab:orange')
            ax[1].step(bin_edges[:-1], (mean_hist/(true_hist_test + 1e-10)), color='tab:orange',  where='post')
            ax[1].axhline(y=1., color='black', linestyle='-')
            ax[1].axhline(y=1.2, color='tab:gray', linestyle='--')
            ax[1].axhline(y=0.8, color='tab:gray', linestyle='--')

            ax[2].set_ylabel(r"$\delta [\%]$")
            ax[2].set_xlabel('truth amplitudes')
            ax[2].set_ylim((0.05, 50))
            ax[2].set_yscale("log")
            ax[2].set_yticks([0.1, 1.0, 10.0])
            ax[2].set_yticklabels([r"$0.1$", r"$1.0$", "$10.0$"])
            ax[2].set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
                               2., 3., 4., 5., 6., 7., 8., 9., 20., 30., 40.,], minor=True)

            ax[2].axhline(y=1.0, linewidth=0.5, linestyle="--", color="grey")

            ax[2].errorbar(bin_center, delta, color='k', linewidth=1.0, fmt=".", capsize=2)

            fig.tight_layout()
            pdf.savefig(fig)
            plt.close()


            # comparison test training
            fig, axs = plt.subplots( 1, 1, figsize=(7,5) )
            axs.hist(delta_test, histtype='step', bins=20, range=(-0.5, 0.5), label='test')
            #axs.hist(delta_train, histtype='step', bins=20, range=(-0.5, 0.5), label='train')
            axs.set_yscale( 'log' )
            axs.set_xlabel( "$\\Delta$" )
            axs.set_ylabel( "number of events" )
            axs.legend()
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close()

            # comparison test training
            fig, axs = plt.subplots( 1, 1, figsize=(7,5) )
            axs.hist(t_model_test, histtype='step', bins=20, range=(-3.0, 3.0), label='test')
            #axs.hist(t_model_train, histtype='step', bins=20, range=(-0.5, 0.5), label='train')
            #axs.set_yscale( 'log' )

            axs.set_xlabel( "$t_{model}$" )
            axs.set_ylabel( "number of events" )

            axs.legend()

            fig.tight_layout()
            pdf.savefig(fig)
            plt.close()

            fig, axs = plt.subplots( 1, 1, figsize=(7,5) )
            axs.hist(t_pred_test, histtype='step', bins=20, range=(-10.,10.), label='test')
            #axs.hist(t_pred_train, histtype='step', bins=20, range=(-25.,25.), label='train')
            #axs.set_yscale( 'log' )

            axs.set_xlabel( "$t_{pred}$" )
            axs.set_ylabel( "number of events" )

            axs.legend()

            fig.tight_layout()
            pdf.savefig(fig)
            plt.close() 


            # correlation sigma_syst and sigma_stat
            fig, axs = plt.subplots( 1, 1, figsize=(7,5) )
            # axs.scatter(sigma_pred, sigma_stoch, color='blue')
            bins = np.logspace(-11, -6, 50)
            h = axs.hist2d(sigma_pred, sigma_stoch, bins=bins, density=True)
            fig.colorbar(h[3], ax=axs, label='Density')

            axs.set_xlabel( "$\\sigma_{stat}$" )
            axs.set_ylabel( "$\\sigma_{syst}$" )

            axs.set_yscale('log')
            axs.set_xscale('log')

            print("sigma_pred min:", sigma_pred.min(), "max:", sigma_pred.max())
            print("sigma_stoch min:", sigma_stoch.min(), "max:", sigma_stoch.max())

            #axs.set_xlim([0, 5e-07])
            #axs.set_ylim([0, 5e-07])
            # axs.legend()

            fig.tight_layout()
            pdf.savefig(fig)
            plt.close() 

            
            
