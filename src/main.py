import argparse
import shutil
import yaml
import torch
import numpy as np

import models
from models import *
from documenter import Documenter
from plotting import Plots


def main():
    parser = argparse.ArgumentParser(description="ArloOnSpot: (N)LO Amplitudes Regression studies")
    parser.add_argument("param_file", help="yaml parameters file")
    parser.add_argument(
        "-c",
        "--use_cuda",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "-p",
        "--plot",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "-d",
        "--model_dir",
        default=None,
    )
    parser.add_argument("-ep", "--epoch", default="")
    parser.add_argument("-r", "--predict", action="store_true", default=False)
    parser.add_argument("--which_cuda", default=0)

    args = parser.parse_args()

    with open(args.param_file) as f:
        params = yaml.load(f, Loader=yaml.FullLoader)
    use_cuda = torch.cuda.is_available() and args.use_cuda

    device = f"cuda:{args.which_cuda}" if use_cuda else "cpu"

    if args.plot:
        doc = Documenter(params["run_name"], existing_run=args.model_dir)
    else:
        doc = Documenter(params["run_name"])

    try:
        shutil.copy(args.param_file, doc.get_file("params.yaml"))
    except shutil.SameFileError:
        pass

    dtype = params.get("dtype", "")
    if dtype == "float64":
        torch.set_default_dtype(torch.float64)
    elif dtype == "float16":
        torch.set_default_dtype(torch.float16)
    elif dtype == "float32":
        torch.set_default_dtype(torch.float32)

    model = params.get("model", "MLP")
    print("model: ", model)
    print("device: ", device)
    print("dtype: ", torch.get_default_dtype())
    try:
        model = getattr(models, model)(params, device, doc)
    except AttributeError:
        raise NotImplementedError(f"build_model: Model class {model} not recognised")

    if not args.plot:
        print("INFO: starting training")
        model.run_training()
    else:
        if args.predict:
            model.prepare_training()
            print("INFO: Loading model: ", args.epoch)
            model.load(args.epoch)
            preds_train, sigma2s_stoch_train, sigmas2_stat_train, sigmas2_tot_train, amps_train = model.predict_werrors(
                model.train_nos_loader
            )
            preds_test, sigma2s_stoch_test, sigmas2_stat_test, sigmas2_tot_test, amps_test = model.predict_werrors(
                model.test_loader
            )

            print("INFO: summary statistics for training data")
            model.statistics("train")

            print("INFO: summary statistics for test data")
            model.statistics("test")

            if params.get("post_calibration", False):
                print("INFO: Running post-hoc calibration")
                preds_test_cal, amps_test_cal, sigma2s_stoch_test_cal, _, _ = model.calibrate()
                plots_test_cal = Plots(
                    preds_test_cal,
                    amps_test_cal,
                    sigma2s_stoch_test_cal,
                    sigmas2_stat_test,
                    sigmas2_tot_test,
                    doc,
                    params,
                    label="calibrated",
                )
                plots_test_cal.plot_amplitudes()

            # start plotting routine
            model.plot_all()
        else:
            model.load_preds("train")
            model.load_preds("test")

            model.statistics("train")
            model.statistics("test")
            if params.get("post_calibration", False):
                # run a simple post-hoc calibration
                print("INFO: Running post-hoc calibration")
                preds_test_cal, amps_test_cal, sigma2s_stoch_test_cal, stat_test, tot_test = model.calibrate()
                plots_test_cal = Plots(
                    preds_test_cal,
                    amps_test_cal,
                    sigma2s_stoch_test_cal,
                    stat_test,
                    tot_test,
                    doc,
                    params,
                    label="calibrated",
                )
                model.save_preds(
                    preds_test_cal, amps_test_cal, sigma2s_stoch_test_cal, stat_test, tot_test, label="calibrated"
                )
                plots_test_cal.plot_amplitudes()

            model.plot_all()

    # save parameter file with new entries
    with open(doc.get_file("final_params.yaml"), "w") as f:
        yaml.dump(model.params, f, default_flow_style=False)


if __name__ == "__main__":
    main()
