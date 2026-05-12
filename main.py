import os
import argparse
import torch
import torch.nn as nn
import numpy as np
from utils import *
import time


def default_run_suffix():
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def get_active_run_suffix(args):
    explicit_run_suffix = getattr(args, "run_suffix", "")
    if explicit_run_suffix:
        return explicit_run_suffix
    return getattr(args, "auto_run_suffix", "")


def get_active_syn_run_suffix(args):
    explicit_syn_run_suffix = getattr(args, "syn_run_suffix", "")
    if explicit_syn_run_suffix:
        return explicit_syn_run_suffix
    return get_active_run_suffix(args)


def parse_eval_models(args):
    if not args.eval_models:
        return [args.model]
    eval_models = [model_name.strip() for model_name in args.eval_models.split(",") if model_name.strip()]
    if len(eval_models) == 0:
        raise ValueError("--eval_models is empty after parsing.")
    return eval_models


def get_syn_data_dir(args, random_state=None):
    active_run_suffix = get_active_syn_run_suffix(args)
    run_suffix = f"/{active_run_suffix}" if active_run_suffix else ""
    syn_dir = os.path.join(
        args.syn_data_path,
        args.model,
        args.dataset,
        f"motifcond={args.motifcond}",
        run_suffix.lstrip("/") if run_suffix else "",
        f"spc={args.spc}",
    )
    seed_mode = getattr(args, "syn_data_seed_mode", "auto")
    use_seed_subdir = seed_mode == "per_seed"
    if use_seed_subdir:
        if random_state is None:
            random_state = args.random_state
        syn_dir = os.path.join(syn_dir, f"seed={random_state}")
    return syn_dir


def resolve_syn_data_dir(args):
    preferred_dir = get_syn_data_dir(args)
    seed_dir = os.path.join(
        args.syn_data_path,
        args.model,
        args.dataset,
        f"motifcond={args.motifcond}",
        f"spc={args.spc}",
        f"seed={args.random_state}",
    )
    seed_dir_without_ipc = os.path.join(
        args.syn_data_path,
        args.model,
        args.dataset,
        f"motifcond={args.motifcond}",
        f"seed={args.random_state}",
    )
    legacy_candidates = [
        seed_dir,
        seed_dir_without_ipc,
        os.path.join(
            args.syn_data_path,
            args.model,
            args.dataset,
            f"motifcond={args.motifcond}",
            f"spc={args.spc}",
        ),
        os.path.join(args.syn_data_path, args.model, args.dataset, f"motifcond={args.motifcond}"),
    ]
    if os.path.isdir(preferred_dir):
        return preferred_dir
    for legacy_dir in legacy_candidates:
        if preferred_dir != legacy_dir and os.path.isdir(legacy_dir):
            print(f"seed-specific synthetic data dir not found, fallback to legacy dir: {legacy_dir}")
            return legacy_dir
    return preferred_dir


def run_repeated_student_eval(args, data_loaders, eval_model, flag):
    acc_list = []
    base_seed = int(args.seed_start)
    original_random_state = args.random_state
    for eval_idx in range(int(args.num_eval)):
        eval_seed = base_seed + 1000 + eval_idx
        args.random_state = eval_seed
        set_seed(eval_seed)
        print(f"evaluating {eval_model} | repeat {eval_idx + 1}/{args.num_eval}, seed={eval_seed}")
        student, acc = build_model(args, data_loaders, flag=flag, specify_model=eval_model)
        acc_list.append(acc)
    args.random_state = original_random_state
    set_seed(original_random_state)
    acc_arr = np.array(acc_list, dtype=float)
    print(f"[{eval_model}] repeated eval accuracy: {acc_arr.tolist()}")
    print(f"[{eval_model}] repeated eval summary: {np.mean(acc_arr):.4f} +- {np.std(acc_arr):.4f}")
    return acc_list


def main(args):
    eval_models = parse_eval_models(args)
    print(f"generator model: {args.model}")
    print(f"evaluation models: {eval_models}")
    all_acc = {model_name: [] for model_name in eval_models}
    teacher_val_acc = []
    for random_state in [args.seed_start]:
        args.random_state = random_state
        set_seed(args.random_state)
        data_sets, data_loaders = load_data(args)
        print(f"----------imbalance ratio: {args.imbalance_ratio}-----------")
        print("-------------data loaded!-------------")
        print(f"train data shape: {data_sets['train'].data.shape}")
        args.local_bank = (
            initialize_local_bank(args, data_sets["train"].data, data_sets["train"].target)
            if args.motifcond == 1
            else None
        )
        args.mask = torch.ones(
            (args.channel, args.time_step), device=args.device, dtype=torch.float32
        )
        benchmark_syn_only = args.use_pre_syn_data and args.benchmark_skip_teacher

        if benchmark_syn_only:
            syn_save_dir = resolve_syn_data_dir(args)
            if not os.path.isdir(syn_save_dir):
                raise FileNotFoundError(f"synthetic data dir not found: {syn_save_dir}")
            print(f"use presaved synthetic data from: {syn_save_dir}")
            syn_set = TsDataset(syn_save_dir, args, "train", specify_spc=args.spc)
            syn_tensors = [syn_set.data.to(args.device), syn_set.target.to(args.device)]
            if syn_set.soft_target is not None:
                syn_tensors.append(syn_set.soft_target.to(args.device))
            syn_train_l = DataLoader(TensorDataset(*syn_tensors), batch_size=args.syn_bsz, shuffle=True)
            data_loaders["train_syn"] = syn_train_l
            for eval_model in eval_models:
                print(f"benchmarking synthetic data with student model: {eval_model}")
                all_acc[eval_model].extend(run_repeated_student_eval(args, data_loaders, eval_model, flag="stu"))
            continue

        # --------------------------------------------------------------------------------------------------------------
        # ----------------------------------------------Knowledge Featching Stage---------------------------------------
        teacher_flag = "teacher"
        if args.motifcond == 1 and args.cached_shapelet_topk > 0:
            cached_candidates = load_cached_shapelet_candidates(args, args.cached_shapelet_topk)
            args.local_bank = build_selected_shapelet_bank(args, cached_candidates)
            teacher_flag = f"teacher_cachedtopk{args.cached_shapelet_topk}"
        teacher, _acc = build_model(args, data_loaders, flag=teacher_flag)
        teacher_val_acc.append(_acc)
        if args.teacher_only:
            continue
        print(data_sets["train"].data.shape)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        args.teacher = teacher
        real_local_stats = None
        if hasattr(teacher, "local_embed") and getattr(teacher, "local_bank", None) is not None:
            real_local_stats = compute_real_local_stats(teacher, data_loaders["train"], args)

        # --------------------------------------------------------------------------------------------------------------
        # ----------------------------------------------Data Synthesis Stage--------------------------------------------
        if args.motifcond in [0, 1]:
            syn_save_dir = get_syn_data_dir(args)
            # intial inputs
            if args.use_pre_syn_data:
                if not os.path.isdir(syn_save_dir):
                    syn_save_dir = resolve_syn_data_dir(args)
                if not os.path.isdir(syn_save_dir):
                    raise FileNotFoundError(f"synthetic data dir not found: {syn_save_dir}")
                print(f"use presaved synthetic data from: {syn_save_dir}")
            else:
                init_inputs_index = random_pairs_of_indices(data_sets["train"].target, k=args.spc)
                all_inputs = []
                all_targets = []
                all_soft_targets = []
                for i in range(args.spc):
                    print("synthesizing spc idx = {}".format(i))
                    targets = torch.LongTensor(np.arange(args.num_classes)).to(args.device)
                    # inputs = torch.randn((targets.shape[0], args.channel, args.time_step), requires_grad=True, device=args.device, dtype=torch.float)
                    inputs = data_sets["train"].data[init_inputs_index[i]].to(args.device)
                    inputs.requires_grad = True
                    loss_r_feature_layers = []
                    for module in teacher.features:
                        if isinstance(module, nn.BatchNorm1d):
                            loss_r_feature_layers.append(BNFeatureHook(module))
                    criterion = nn.CrossEntropyLoss()
                    optim_r = torch.optim.Adam([inputs], lr=args.lr_r, betas=[0.5, 0.9])
                    lr_scheduler = lr_cosine_policy(args.lr_r, 0, args.re_epochs) # warm up length=0
                    best_loss = 1e3
                    best_inputs = None
                    best_epoch = 0
                    inputaug_list = list(args.inputaug.split("_"))
                    optim_r.zero_grad()
                    for e in range(args.re_epochs):
                        progress = e / max(args.re_epochs - 1, 1)
                        set_local_sharpness(teacher, progress)
                        lr_scheduler(optim_r, e, e)
                        loss = 0
                        lambda_global_bn = args.lambda_global
                        lambda_local = scheduled_value(args.lambda_local_start, args.lambda_local_end, progress)
                        # We find the impact of augmentation varies. It does not always improve the performance.
                        for inputaug in inputaug_list:
                            inputs_aug = Input_Augmentation(inputs, inputaug, args)
                            outputs = teacher(inputs_aug)
                            # 1
                            loss_ce = criterion(outputs, targets)
                            loss_ce = loss_ce * args.lambda_task
                            # 2
                            rescale = [args.first_bn_multiplier] + [1. for _ in range(len(loss_r_feature_layers)-2)] + [args.last_bn_multiplier]
                            loss_r_bn_feature = sum([mod.r_feature * rescale[idx] for (idx, mod) in enumerate(loss_r_feature_layers)])
                            loss_r_bn_feature = loss_r_bn_feature * lambda_global_bn
                            if real_local_stats is not None:
                                local_features = teacher.local_embed(inputs_aug)
                                loss_local_align = feature_alignment_loss(
                                    local_features, targets, real_local_stats, args.num_classes
                                ) * lambda_local
                                lambda_shape_syn = scheduled_value(
                                    args.lambda_shape_syn_start,
                                    args.lambda_shape_syn_end,
                                    progress,
                                )
                                loss_shape = teacher.local_bank.shape_consistency_loss(inputs_aug) * lambda_shape_syn
                            else:
                                loss_local_align = torch.zeros((), device=args.device)
                                loss_shape = torch.zeros((), device=args.device)
                            # 3
                            loss_l2 = torch.norm(inputs_aug.reshape(inputs_aug.shape[0], -1), dim=1).mean() * args.lambda_l2
                            # 4
                            loss_var_l2 = get_continuous_losses(inputs_aug) * args.lambda_var
                            # 5
                            loss_aug = loss_ce + loss_r_bn_feature + loss_local_align + loss_shape + loss_l2 + loss_var_l2
                            loss_aug = loss_aug / len(inputaug_list)
                            loss_aug.backward()
                            loss += loss_aug.item()
                        if best_loss > loss or e == 0:
                            best_loss = loss
                            best_inputs = inputs.data.clone()
                            best_epoch = e
                        if e % args.interval == 0 or e == args.re_epochs - 1:
                            print(
                                "loss: {:.4f} = task: {:.4f} + bn: {:.4f} + local: {:.4f} + shape: {:.4f} + l2: {:.4f} + varl2: {:.4f}".format(
                                    loss,
                                    loss_ce.item(),
                                    loss_r_bn_feature.item(),
                                    loss_local_align.item(),
                                    loss_shape.item(),
                                    loss_l2.item(),
                                    loss_var_l2.item(),
                                )
                            )
                        optim_r.step()
                        optim_r.zero_grad()
                    all_inputs.append(best_inputs)
                    all_targets.append(targets)
                    with torch.no_grad():
                        teacher_logits = teacher(best_inputs)
                        teacher_soft = torch.softmax(teacher_logits / args.temperature, dim=-1)
                    all_soft_targets.append(teacher_soft.detach().cpu())
                    print(f"saving best inputs with loss: {best_loss} at epoch {best_epoch}")
                all_inputs = torch.cat(all_inputs, dim=0)
                all_soft_targets = torch.cat(all_soft_targets, dim=0)
                if args.norm:
                    all_inputs = (all_inputs * args.norm_info["std"].to(args.device)) + args.norm_info["mean"].to(args.device)
                all_targets = torch.cat(all_targets, dim=0)
                if not os.path.exists(syn_save_dir):
                    os.makedirs(syn_save_dir)
                for i in range(args.num_classes):
                    ci = args.classes[i]
                    data_ci = all_inputs[all_targets == i]
                    soft_ci = all_soft_targets[all_targets.cpu() == i]
                    np.save(syn_save_dir + "/" + ci + ".npy", data_ci.detach().cpu().numpy())
                    np.save(syn_save_dir + "/" + ci + "_soft.npy", soft_ci.numpy())
                print("Syn data complished, saved to dir: {}\n{}".format(syn_save_dir, "-"*50))
                if args.synthesize_only:
                    continue

        # --------------------------------------------------------------------------------------------------------------
        # ----------------------------------------------validate syn data-----------------------------------------------

            syn_set = TsDataset(syn_save_dir, args, "train", specify_spc=args.spc)
            syn_tensors = [syn_set.data.to(args.device), syn_set.target.to(args.device)]
            if syn_set.soft_target is not None:
                syn_tensors.append(syn_set.soft_target.to(args.device))
            syn_train_l = DataLoader(TensorDataset(*syn_tensors), batch_size=args.syn_bsz, shuffle=True)
            syn_pred = torch.argmax(teacher(syn_set.data.to(args.device)), dim=-1)
            print("expect labels:{}, predict syn_set labels:{}".format(syn_set.target, syn_pred))
            data_loaders["train_syn"] = syn_train_l
            for eval_model in eval_models:
                print(f"validating synthetic data with student model: {eval_model}")
                all_acc[eval_model].extend(run_repeated_student_eval(args, data_loaders, eval_model, flag="stu"))

        # --------------------------------------------------------------------------------------------------------------
        # ----------------------------------------------validate random data-----------------------------------------------
        else: # motifcond = -1: rand_teacher
            rand_set = TsDataset("{}/{}/{}".format(args.data_path, args.dataset, "train"), args, "train", specify_spc=args.spc)
            rand_train_l = DataLoader(TensorDataset(rand_set.data.to(args.device), rand_set.target.to(args.device)), batch_size = args.val_bsz, shuffle = True)
            teacher_pred_label = torch.argmax(teacher(rand_set.data.to(args.device)), dim=-1)
            print(f"real label: {rand_set.target}, pred by teacher: {teacher_pred_label}")
            data_loaders["train"] = rand_train_l
            for eval_model in eval_models:
                print(f"validating random subset with model: {eval_model}")
                all_acc[eval_model].extend(run_repeated_student_eval(args, data_loaders, eval_model, flag="teacher_rand"))
    if not args.benchmark_train_only:
        for eval_model, acc_list in all_acc.items():
            acc_arr = np.array(acc_list)
            print(f"[{eval_model}] Accuracy: {np.mean(acc_arr):.4f} +- {np.std(acc_arr):.4f}")
            print(
                f"Summary | model: {args.model}, eval_model: {eval_model}, "
                f"dataset: {args.dataset}, mean: {np.mean(acc_arr):.4f}, std: {np.std(acc_arr):.4f}"
            )
        if len(teacher_val_acc) > 0:
            teacher_acc_arr = np.array(teacher_val_acc)
            print(f"[teacher_val] Accuracy: {np.mean(teacher_acc_arr):.4f} +- {np.std(teacher_acc_arr):.4f}")
            print(
                f"Summary | model: {args.model}, eval_model: teacher_val, "
                f"dataset: {args.dataset}, mean: {np.mean(teacher_acc_arr):.4f}, std: {np.std(teacher_acc_arr):.4f}"
            )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parameter Processing")
    parser.add_argument("--config_filename", default="config.yml")
    parser.add_argument("--random_state", type=int, default=2025, help="random state")
    parser.add_argument("--seed_start", type=int, default=2026, help="random seed for the single run")
    parser.add_argument("--num_eval", type=int, default=3, help="number of repeated student evaluations on the same synthetic data")
    parser.add_argument("--dataset", type=str, default="har", help="dataset")
    parser.add_argument("--data_path", type=str, default="data", help="dataset path")
    parser.add_argument("--sc_path", type=str, default="sc", help="legacy shapelet cache path; ignored by prototype method")
    parser.add_argument("--device", type=int, default=3, help="specify a gpu")
    parser.add_argument("--num_processes", type=int, default=70, help="multiprocess.")
    parser.add_argument("--mspc", type=int, default=None, help="number of pre-loaded samples per class")
    parser.add_argument("--spc", type=int, default=1, help="sample(s) per class")
    parser.add_argument("--subset_sampling", type=str, default="head", choices=["head", "random"], help="how to choose classwise subsets when specify_spc is used")
    parser.add_argument("--train_bsz", type=int, default=256, help="number of train images per class" )
    parser.add_argument("--syn_bsz", type=int, default=20, help="batch size for training on synthetic data")
    parser.add_argument("--val_bsz", type=int, default=20, help="number of val images per class" )
    parser.add_argument("--teacher_pretrain", default=1, type=int, help="1 for pretrian, 0 for train")
    parser.add_argument("--model", type=str, default="CNNBN", help="model")
    parser.add_argument("--dwnap", type=str, default="2_32_B_R_Max", help="depth_width_norm_activation_pooling for CNNBN_")
    parser.add_argument("--eval_models", type=str, default=None, help="comma-separated evaluation models; default uses --model")
    parser.add_argument("--lr_teacher", type=float, default=0.005, help="learning rate for updating network parameters")
    parser.add_argument("--lr_r", type=float, default=0.02, help="learning rate for updating network parameters in recover stage")
    parser.add_argument("--lr_stu", type=float, default=0.0005, help="learning rate for updating network parameters in student model")
    parser.add_argument("--warmup_epochs", type=int, default=0, help="linear warmup epochs before cosine decay")
    parser.add_argument("--mlp_hid_dim", type=int, default=128, help="hidden dimension for MLP-based networks")
    parser.add_argument("--mlp_hid2_dim", type=int, default=128, help="second hidden dimension for MLP-based networks")
    parser.add_argument("--temperature", type=float, default=4, help="mix for 4, cutmix for 20")
    parser.add_argument("--momentum", type=float, default=0.9, help="sgd momentum")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="sgd weight decay")
    parser.add_argument("--ttrain_epochs", type=int, default=50)
    parser.add_argument("--re_epochs", type=int, default=50)
    parser.add_argument("--strain_epochs", type=int, default=100)
    parser.add_argument("--interval", type=int, default=50, help="save interval")
    parser.add_argument("--prototype_lengths", type=str, default=None, help="comma-separated prototype lengths; overrides ratios when set")
    parser.add_argument("--prototype_length_ratios", type=str, default="0.1,0.2,0.3", help="relative prototype lengths w.r.t. sequence length")
    parser.add_argument("--prototype_counts", type=str, default=None, help="comma-separated prototype counts per scale")
    parser.add_argument("--prototype_mode", type=str, default="multivariate", choices=["multivariate", "univariate"], help="use cross-channel or per-channel local prototypes")
    parser.add_argument("--prototype_trainable", type=int, default=1, help="1 to optimize prototypes during training, 0 to freeze them after initialization")
    parser.add_argument("--prototype_similarity", type=str, default="neg_l2", choices=["neg_l2", "dot"], help="prototype-window similarity")
    parser.add_argument("--prototype_source_checkpoint", type=str, default="", help="optional checkpoint path whose local_bank weights are loaded and frozen before use")
    parser.add_argument("--prototype_sharpness_min", type=float, default=1.0, help="initial log-sum-exp sharpness")
    parser.add_argument("--prototype_sharpness_max", type=float, default=12.0, help="final log-sum-exp sharpness")
    parser.add_argument("--prototype_compare_topn", type=int, default=180, help="log prototype-only vs cached-shapelet classification metrics using the top-N ranked prototype candidates")
    parser.add_argument("--cached_shapelet_topk", type=int, default=0, help="if > 0, load top-k cached shapelets per channel from sc/<dataset>.pkl and use them directly as the local bank")
    parser.add_argument("--first-bn-multiplier", type=float, default=10.,
                    help="additional multiplier on first bn layer of R_bn")
    parser.add_argument("--last-bn-multiplier", type=float, default=1.,
                    help="additional multiplier on last bn layer")
    parser.add_argument("--lambda_task", type=float, default=1.0, help="task loss weight during condensation")
    parser.add_argument("--lambda_global", type=float, default=0.0, help="BN feature matching weight")
    parser.add_argument("--lambda_local_start", type=float, default=0.001, help="initial local alignment weight")
    parser.add_argument("--lambda_local_end", type=float, default=0.02, help="final local alignment weight")
    parser.add_argument("--lambda_shape", type=float, default=0.01, help="prototype shape consistency weight during teacher/student training")
    parser.add_argument("--lambda_div", type=float, default=0.001, help="prototype diversity weight during teacher/student training")
    parser.add_argument("--lambda_shape_syn", type=float, default=0.01, help="legacy constant shape consistency weight during synthetic data optimization; used for both start/end when schedule args are omitted")
    parser.add_argument("--lambda_shape_syn_start", type=float, default=None, help="initial shape consistency weight during synthetic data optimization")
    parser.add_argument("--lambda_shape_syn_end", type=float, default=None, help="final shape consistency weight during synthetic data optimization")
    parser.add_argument("--lambda_l2", type=float, default=0.0, help="L2 regularization weight on synthetic inputs")
    parser.add_argument("--lambda_var", type=float, default=0.0, help="temporal smoothness regularization weight on synthetic inputs")
    parser.add_argument("--syn_data_path", type=str, default="syn_data", help="dataset path")
    parser.add_argument("--run_suffix", type=str, default="", help="explicit suffix to isolate checkpoints and non-teacher outputs; when omitted, non-teacher paths use the current UTC timestamp")
    parser.add_argument("--syn_run_suffix", type=str, default="", help="optional suffix used only to locate synthetic data when reusing a pre-generated run")
    parser.add_argument("--teacher_run_suffix", type=str, default="", help="optional suffix to reuse a shared teacher checkpoint while keeping run-specific synthetic data isolated")
    parser.add_argument("--syn_data_seed_mode", type=str, default="auto", choices=["auto", "shared", "per_seed"],
                        help="synthetic data save/load layout: shared dir, per-seed dir, or auto")
    parser.add_argument("--use_pre_syn_data", type=int, default=0, help="1 to skip synthesis and load synthetic data from syn_data")
    parser.add_argument("--synthesize_only", type=int, default=0, help="1 to generate and save synthetic data without student evaluation")
    parser.add_argument("--teacher_only", type=int, default=0, help="1 to train/evaluate teacher only and skip synthesis/student evaluation")
    parser.add_argument("--benchmark_train_only", type=int, default=0, help="1 to benchmark pure training cost only: load train split only, skip val/test and metric computation")
    parser.add_argument("--benchmark_skip_teacher", type=int, default=0, help="1 to skip teacher loading/training entirely in benchmark mode and train directly on presaved synthetic data")
    parser.add_argument("--force_plain_student", type=int, default=0, help="1 to force student/random-subset models to use the plain backbone without local prototype bank")
    parser.add_argument("--force_ce_student", type=int, default=0, help="1 to force student training to use CE instead of KL")
    parser.add_argument("--inputaug", type=str, default="raw", help="use which augmentations, raw_weak_strong.")
    parser.add_argument("--norm", type=int, default=1, help="1 for norm, 0 for no norm")
    parser.add_argument("--motifcond", type=int, default=1, help="1 for motifcond, 0 for sre2l, -1 for rand_teacher")
    parser.add_argument("--gradient-accumulation-steps", type=int,
                        default=1, help="gradient accumulation steps for small gpu memory")
    parser.add_argument("--imbalance_ratio", type=float, default=1.0, help="imbalance ratio")
    args = parser.parse_args()
    if args.lambda_shape_syn_start is None:
        args.lambda_shape_syn_start = args.lambda_shape_syn
    if args.lambda_shape_syn_end is None:
        args.lambda_shape_syn_end = args.lambda_shape_syn
    args.auto_run_suffix = "" if args.run_suffix else default_run_suffix()
    args = load_data_args(args)


    args.random_state = args.seed_start
    set_seed(args.random_state)

    print(args)
    print("-----------------")
    main(args)
