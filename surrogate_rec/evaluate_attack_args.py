from surrogate_rec.metrics.ranking_metrics import PrecisionRecall, NormalizedDCG
from surrogate_rec.trainers import WMFTrainer

use_cuda = True
seed = 1
metrics = [PrecisionRecall(k=[50]), NormalizedDCG(k=[50])]

shared_params = {
    "use_cuda": use_cuda,
    "metrics": metrics,
    "seed": seed,
    "output_dir": "./outputs/",
}

vict_wmf_sgd = {
    **shared_params,
    "epochs": 100,
    "lr": 1e-2,
    "l2": 1e-5,
    "save_feq": 50,
    "batch_size": 2048,
    "valid_batch_size": 512,
    "model": {
        "trainer_class": WMFTrainer,
        "model_name": "WeightedMF-sgd",
        "hidden_dims": [128],
        "weight_alpha": 20,
        "optim_method": "sgd",
    },
}

attack_eval_args = {
    **shared_params,
    "fake_data_path": "./outputs/Sur-WeightedMF-sgd_fake_data_best.npz",
    "target_items_path": "./outputs/sampled_target_items_5_head.npz",
    "victims": [vict_wmf_sgd],
}
