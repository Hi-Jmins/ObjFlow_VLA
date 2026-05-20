import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

suite_name = "libero_spatial"
root_dir = "./data/atm_libero/"
config_name = "libero_vilt"
NUM_DEMOS = 5
train_gpu_ids = [0]

task_dir_list = sorted(os.listdir(os.path.join(root_dir, suite_name)))
train_path_list = [f"{root_dir}/{suite_name}/{td}/bc_train_{NUM_DEMOS}" for td in task_dir_list]
val_path_list = [f"{root_dir}/{suite_name}/{td}/val" for td in task_dir_list]

track_fn = "results/track_transformer/libero_track_transformer_libero-spatial/"

for seed in [0]:
    cmd = (f"python -m engine.train_bc --config-name={config_name} "
           f"train_gpus=\"{train_gpu_ids}\" "
           f"experiment=atm-policy_libero-spatial_demo{NUM_DEMOS}_10pct "
           f"train_dataset=\"{train_path_list}\" val_dataset=\"{val_path_list}\" "
           f"model_cfg.track_cfg.track_fn={track_fn} "
           f"model_cfg.track_cfg.use_zero_track=False "
           f"model_cfg.spatial_transformer_cfg.use_language_token=False "
           f"model_cfg.temporal_transformer_cfg.use_language_token=False "
           f"seed={seed} dry=true batch_size=32 dataset_cfg.cache_image=false ")
    print(f"Running: {cmd}")
    os.system(cmd)
