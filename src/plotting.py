import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from matplotlib.backends.backend_pdf import PdfPages

class Plots:
    def __init__(self, preds, sigma_test, truth, 
                 preds_train, sigma_train, truth_train, doc, params):
        self.true_amps = truth
        self.pred_amps = preds
        self.doc = doc
        self.params = params

    def plot_amplitudes(self, preds, sig_test, truth,
                        preds_training, sig_training, truth_training, ):
        
        preds_test = np.mean(preds, axis=1)
        sigma_pred = np.std(preds, axis=1)
        sigma_stoch = np.sqrt(np.mean(sig_test, axis=1))
        sigma_tot = np.sqrt(sigma_pred**2 + sigma_stoch**2)
        true_test = np.mean(truth, axis=1)
        print(true_test.shape)

        preds_train = np.mean(preds_training, axis=1)
        sigma_pred_train = np.std(preds_training, axis=1)
        sigma_stoch_train = np.sqrt(np.mean(sig_training, axis=1))
        sigma_tot_train = np.sqrt(sigma_pred_train**2 + sigma_stoch_train**2)
        true_train = np.mean(truth_training, axis=1)

        bins=np.logspace(-9, -3, 21)
        # values = np.array([])
        values, true_test_bin =[], []

        print(preds.shape[1])

        for i in range(preds.shape[1]):
            hist, bin_edges = np.histogram(preds[:, i], bins=bins)
            values.append(hist)
        values = np.stack(values, axis=1)
        mean_hist = np.mean(values, axis=1)
        std_hist = np.std(values, axis=1)
        true_hist_test, bin_edges = np.histogram(true_test, bins=bins)

        delta_test = (true_test/preds_test) - 1
        delta_train = (true_train/preds_train) - 1
        t_model_test = (preds_test - true_test)/(sigma_stoch + 1e-10)
        t_model_train = (preds_train - true_train)/(sigma_stoch_train + 1e-10)
        t_pred_test = (preds_test - true_test)/(sigma_pred + 1e-10)
        t_pred_train = (preds_train - true_train)/(sigma_pred_train + 1e-10)
        
        with PdfPages(self.doc.basedir+'/hist_test_amps.pdf') as pdf:
        
            fig, [ax1,ax2] = plt.subplots(2,1,figsize=[7,5], sharex=True, gridspec_kw={'height_ratios':[2,1]})
            # add ratio plot for test/true
            ax1.hist(preds_test, histtype='step', bins=bins, label='pred' )
            ax1.hist(true_test, histtype='step', bins=bins, label='true', color='C3')
            ax1.step(bin_edges[:-1], mean_hist, where='post', label="mean", color='C1')
            ax1.fill_between(bin_edges[:-1], mean_hist+std_hist, mean_hist-std_hist, step="post", alpha=.3, color='C1')


            ax1.set_yscale( 'log' )
            ax1.set_xscale( 'log' )
            # ax1.set_xlabel( "truth amplitudes" )
            ax1.set_ylabel( "number of events" )
            ax1.legend()

            ax2.set_xlabel('truth amplitudes')
            ax2.set_ylabel("ratio test/true")
            ax2.set_ylim(.2,1.7)
            ax2.get_xticklabels()

            ax2.fill_between(bin_edges[:-1], ((mean_hist-std_hist)/(true_hist_test)), ((mean_hist+std_hist)/(true_hist_test)), step='post',alpha=.3, color='tab:orange')
            ax2.step(bin_edges[:-1], (mean_hist/(true_hist_test + 1e-10)), color='tab:orange',  where='post')
            ax2.axhline(y=1, color='tab:gray', linestyle='--')

            fig.tight_layout()
            pdf.savefig(fig)
            plt.close()


            # comparison test training
            fig, axs = plt.subplots( 1, 1, figsize=(7,5) )
            axs.hist(delta_test, histtype='step', bins=20, range=(-0.5, 0.5), label='test')
            axs.hist(delta_train, histtype='step', bins=20, range=(-0.5, 0.5), label='train')
            axs.set_yscale( 'log' )
            axs.set_xlabel( "$\Delta$" )
            axs.set_ylabel( "number of events" )
            axs.legend()
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close()

            # comparison test training
            fig, axs = plt.subplots( 1, 1, figsize=(7,5) )
            axs.hist(t_model_test, histtype='step', bins=20, range=(-0.5, 0.5), label='test')
            axs.hist(t_model_train, histtype='step', bins=20, range=(-0.5, 0.5), label='train')
            axs.set_yscale( 'log' )

            axs.set_xlabel( "$t_{model}$" )
            axs.set_ylabel( "number of events" )

            axs.legend()

            fig.tight_layout()
            pdf.savefig(fig)
            plt.close()

            fig, axs = plt.subplots( 1, 1, figsize=(7,5) )
            axs.hist(t_pred_test, histtype='step', bins=20, range=(-25.,25.), label='test')
            axs.hist(t_pred_train, histtype='step', bins=20, range=(-25.,25.), label='train')
            axs.set_yscale( 'log' )

            axs.set_xlabel( "$t_{pred}$" )
            axs.set_ylabel( "number of events" )

            axs.legend()

            fig.tight_layout()
            pdf.savefig(fig)
            plt.close() 
