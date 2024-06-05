import numpy as np
import matplotlib.pyplot as plt

class Plots:
    def __init__(self, preds, truth, doc, params):
        self.true_amps = truth
        self.pred_amps = preds
        self.doc = doc
        self.params = params
        print("preds: ",len(preds))
        print("truth: ", len(truth))


    def plot_amplitudes(self, preds, truth, ):
        fig, axs = plt.subplots( 1, 1, figsize=(7,5) )

        bins=np.logspace(-9, -3, 21)
        axs.hist(self.true_amps, histtype='step', bins=bins, color='r', label='true' )
        axs.hist(self.pred_amps, histtype='step', bins=bins, label='pred' )

        axs.set_yscale( 'log' )
        axs.set_xscale( 'log' )

        axs.set_xlabel( "truth amplitudes" )
        axs.set_ylabel( "number of events" )

        axs.legend()

        fig.tight_layout()
        fig.savefig(self.doc.basedir+'/hist_test_amps.pdf', format='pdf')
