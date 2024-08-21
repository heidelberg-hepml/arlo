import argparse
import shutil
import yaml
import torch
import numpy as np

import models
from models import *
from documenter import Documenter

def main():
    parser = argparse.ArgumentParser(description='ArloOnSpot: (N)LO Amplitudes Regression studies')
    parser.add_argument('param_file', help='yaml parameters file')
    parser.add_argument('-c', '--use_cuda', action='store_true', default=False,)
    parser.add_argument('-p', '--plot', action='store_true', default=False,)
    parser.add_argument('-d', '--model_dir', default=None,)
    parser.add_argument('-ep', '--epoch', default='')
    parser.add_argument('-r', '--predict', action='store_true', default=False)
    parser.add_argument('--which_cuda', default=0)

    args = parser.parse_args()

    with open(args.param_file) as f:
        params = yaml.load(f, Loader=yaml.FullLoader)
    use_cuda = torch.cuda.is_available() and args.use_cuda

    device = f'cuda:{args.which_cuda}' if use_cuda else 'cpu'
    print('device: ', device)

    if args.plot:
        doc = Documenter(params['run_name'], existing_run=args.model_dir)
    else:
        doc = Documenter(params['run_name'])

    try:
        shutil.copy(args.param_file, doc.get_file('params.yaml'))
    except shutil.SameFileError:
        pass

    dtype = params.get('dtype', '')
    if dtype=='float64':
        torch.set_default_dtype(torch.float64)
    elif dtype=='float16':
        torch.set_default_dtype(torch.float16)
    elif dtype=='float32':
        torch.set_default_dtype(torch.float32)

    model = params.get("model", "MLP")
    print('model: ', model)
    print("device!")
    print('device: ', device)
    try:
        model = getattr(models, model)(params, device, doc)
    except AttributeError:
        raise NotImplementedError(f"build_model: Model class {model} not recognised")

    if not args.plot:
        model.run_training()
    else:
        if args.predict:
            model.run_training()
            model.load(args.epoch)
            amps_pred, amps_true = model.predict()
            model.plot_all(amps_pred, amps_true)
        else:
            amps_pred = np.load(doc.basedir+'/pred_amps.npy')
            amps_true = np.load(doc.basedir+'/true_amps.npy')
            amps_sigma2s = np.load(doc.basedir+'/sigma2s_amps.npy')
            train_pred = np.load(doc.basedir+'/pred_train.npy')
            train_true = np.load(doc.basedir+'/amps_train.npy')
            train_sigma2s = np.load(doc.basedir+'/sigma2s_train.npy')
            model.statistics(preds_list=amps_pred, sigma2s_list=amps_sigma2s, amps_list=amps_true)
            model.cut_data(preds_list=amps_pred, sigma2s_list=amps_sigma2s, amps_list=amps_true)
            # model.plot_all(preds=amps_pred, sigma_test=amps_sigma2s, truth=amps_true,
            #               preds_train=train_pred, sigma_train=train_sigma2s, truth_train=train_true)

    # save parameter file with new entries
    with open(doc.get_file('final_params.yaml'), 'w') as f:
        yaml.dump(model.params, f, default_flow_style=False)

if __name__=='__main__':
    main()


