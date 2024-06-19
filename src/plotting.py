import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.backends.backend_pdf import PdfPages

class Plots:
    def __init__(self, preds, sigma_stoch, sigma_pred, truth, doc, params):
        self.true_amps = truth
        self.pred_amps = preds
        self.doc = doc
        self.params = params

    def plot_amplitudes(self, preds, sig_stoch, sig_pred, truth, ):
        with PdfPages(self.doc.basedir+'/hist_test_amps.pdf') as pdf:
            fig, axs = plt.subplots( 1, 1, figsize=(7,5) )

            bins=np.logspace(-9, -3, 21)

            delta_test = (truth/preds) - 1
            t_model = (preds - truth)/(sig_stoch + 1e-10)
            t_pred = (preds - truth)/(sig_pred + 1e-10)

            print(t_model.size)
            print(np.min(t_model))
            print(np.max(t_model))
            print(sig_pred)
            print(t_pred.size)
            print(np.min(t_pred))
            print(np.max(t_pred))
            
            bin_means, bin_edges, binnumber = stats.binned_statistic(preds, truth, statistic='mean', bins=bins)

            axs.hist(preds, histtype='step', bins=bins, label='pred' )
            axs.hist(truth, histtype='step', bins=bins, label='true' )

            axs.set_yscale( 'log' )
            axs.set_xscale( 'log' )

            axs.set_xlabel( "truth amplitudes" )
            axs.set_ylabel( "number of events" )

            axs.legend()
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close()

            fig, axs = plt.subplots( 1, 1, figsize=(7,5) )
            axs.hist(delta_test, histtype='step', bins=20, range=(-1.0, 2.1))
            axs.set_yscale( 'log' )
            axs.set_xlabel( "$\Delta^{(test)}$" )
            axs.set_ylabel( "number of events" )
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close()


            fig, axs = plt.subplots( 1, 1, figsize=(7,5) )
            axs.hist(t_model, histtype='step', bins=20, range=(-0.5, 0.1), label='$t_{model}$')
            # axs.hist(t_pred, histtype='step', bins=bins, label='$t_{pred}$')

            axs.set_yscale( 'log' )

            axs.set_xlabel( "$t_x$" )
            axs.set_ylabel( "number of events" )

            axs.legend()

            fig.tight_layout()
            pdf.savefig(fig)
            plt.close()

            
