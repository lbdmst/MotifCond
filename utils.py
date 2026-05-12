import copy
import os
import random
import ipdb
import time
import torch
import torch.nn as nn
import numpy as np
import yaml
from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F
import model.TSmodels as TSmodels
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from collections import Counter

try:
    from imblearn.over_sampling import RandomOverSampler
except Exception:
    RandomOverSampler = None

try:
    import torcheval.metrics as te_metrics
except Exception:
    te_metrics = None

from torchmetrics.classification import (
    MulticlassAccuracy as TMAccuracy,
    MulticlassPrecision as TMPrecision,
    MulticlassRecall as TMRecall,
    MulticlassF1Score as TMF1Score,
    MulticlassAUROC as TMAUROC,
    MulticlassAveragePrecision as TMAveragePrecision,
)

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    np.random.seed(seed)  # Numpy module.
    random.seed(seed)  # Python random module.
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_default_dtype(torch.float32)
    return None


def build_multiclass_metrics(num_classes):
    if te_metrics is not None:
        return {
            'Accuracy': te_metrics.MulticlassAccuracy(),
            'Precision': te_metrics.MulticlassPrecision(num_classes=num_classes, average='macro'),
            'Recall': te_metrics.MulticlassRecall(num_classes=num_classes, average='macro'),
            'F1': te_metrics.MulticlassF1Score(num_classes=num_classes, average='macro'),
            'AUROC': te_metrics.MulticlassAUROC(num_classes=num_classes, average='macro'),
            'AUPRC': te_metrics.MulticlassAUPRC(num_classes=num_classes, average='macro'),
        }
    return {
        'Accuracy': TMAccuracy(num_classes=num_classes, average='macro'),
        'Precision': TMPrecision(num_classes=num_classes, average='macro'),
        'Recall': TMRecall(num_classes=num_classes, average='macro'),
        'F1': TMF1Score(num_classes=num_classes, average='macro'),
        'AUROC': TMAUROC(num_classes=num_classes, average='macro'),
        'AUPRC': TMAveragePrecision(num_classes=num_classes, average='macro'),
    }

def load_data_args(args):
    args.motifcond = int(args.motifcond)
    with open(args.config_filename) as f:
        config = yaml.full_load(f)
    args.device = 'cuda:'+ str(args.device) if torch.cuda.is_available() else 'cpu'
    data_args = config['data']
    args.num_classes = data_args[args.dataset]['num_classes']
    args.channel = data_args[args.dataset]['channel']
    args.time_step = data_args[args.dataset]['time_step']
    return args


def load_data(args):
    args.classes = [str(i).zfill(5) for i in range(args.num_classes)]
    args.norm_info = None
    train_set = TsDataset("{}/{}/{}".format(args.data_path, args.dataset, 'train'), args, flag='train')
    train_loader = DataLoader(TensorDataset(train_set.data.to(args.device), train_set.target.to(args.device)), batch_size = args.train_bsz, shuffle = True)
    if getattr(args, "benchmark_train_only", 0):
        data_sets = {'train': train_set}
        data_loaders = {'train': train_loader}
        print(f"train:{train_set.data.shape}")
        return data_sets, data_loaders
    # print(f'norm is {args.norm}, norm info is {args.norm_info}')
    val_set = TsDataset("{}/{}/{}".format(args.data_path, args.dataset, 'val'), args, flag='val')
    test_set = TsDataset("{}/{}/{}".format(args.data_path, args.dataset, 'test'), args, flag='test')
    val_loader = DataLoader(TensorDataset(val_set.data.to(args.device), val_set.target.to(args.device)), batch_size = args.val_bsz, shuffle = True)
    test_loader = DataLoader(TensorDataset(test_set.data.to(args.device), test_set.target.to(args.device)), batch_size = args.val_bsz, shuffle = True)
    data_sets = {'train':train_set, 'val':val_set, 'test':test_set}
    data_loaders = {'train':train_loader, 'val': val_loader, 'test': test_loader}
    print(f"train:{train_set.data.shape}, val:{val_set.data.shape}, test:{test_set.data.shape}")
    return data_sets, data_loaders


def parse_int_list(spec, default):
    if spec is None:
        return list(default)
    if isinstance(spec, (list, tuple)):
        return [int(v) for v in spec]
    values = [item.strip() for item in str(spec).split(",") if item.strip()]
    if not values:
        return list(default)
    return [int(v) for v in values]


def random_oversample_numpy(x, y, random_state=0):
    rng = np.random.default_rng(random_state)
    classes, counts = np.unique(y, return_counts=True)
    max_count = int(counts.max())
    sampled_indices = []
    for cls in classes:
        cls_indices = np.flatnonzero(y == cls)
        if cls_indices.size == 0:
            continue
        extra = max_count - cls_indices.size
        if extra > 0:
            extra_indices = rng.choice(cls_indices, size=extra, replace=True)
            cls_indices = np.concatenate([cls_indices, extra_indices], axis=0)
        sampled_indices.append(cls_indices)
    sampled_indices = np.concatenate(sampled_indices, axis=0)
    rng.shuffle(sampled_indices)
    return x[sampled_indices], y[sampled_indices]


def resolve_prototype_lengths(args):
    if getattr(args, "prototype_lengths", None):
        lengths = parse_int_list(args.prototype_lengths, [])
    else:
        ratios = getattr(args, "prototype_length_ratios", "0.1,0.2,0.3")
        ratio_values = [float(item.strip()) for item in str(ratios).split(",") if item.strip()]
        lengths = [max(3, min(args.time_step, int(round(args.time_step * ratio)))) for ratio in ratio_values]
    lengths = sorted(set(lengths))
    return [length for length in lengths if length <= args.time_step]


def resolve_prototype_counts(args, num_scales, train_size):
    if getattr(args, "prototype_counts", None):
        counts = parse_int_list(args.prototype_counts, [])
        if len(counts) == 1 and num_scales > 1:
            counts = counts * num_scales
        if len(counts) != num_scales:
            raise ValueError("prototype_counts must provide one value or match the number of prototype scales.")
        return counts
    base = max(1, int(round(np.sqrt(max(train_size, 1) / max(args.num_classes, 1)))))
    adaptive = max(1, min(base + args.channel, max(2, args.num_classes * max(1, args.channel))))
    return [adaptive for _ in range(num_scales)]


def build_local_prototype_bank(args, train_data, train_labels=None):
    lengths = resolve_prototype_lengths(args)
    counts = resolve_prototype_counts(args, len(lengths), train_data.shape[0])
    bank = TSmodels.LocalPrototypeBank(
        c_in=args.channel,
        seq_len=args.time_step,
        num_classes=args.num_classes,
        prototypes_per_scale=counts,
        prototype_lengths=lengths,
        mode=args.prototype_mode,
        similarity=args.prototype_similarity,
        sharpness_init=args.prototype_sharpness_min,
        sharpness_min=args.prototype_sharpness_min,
        sharpness_max=args.prototype_sharpness_max,
    ).to(args.device)
    bank.initialize_from_data(train_data.to(args.device), None if train_labels is None else train_labels.to(args.device))
    trainable = bool(int(getattr(args, "prototype_trainable", 1)))
    for parameter in bank.parameters():
        parameter.requires_grad = trainable
    print(
        f"prototype bank | mode: {args.prototype_mode}, lengths: {lengths}, counts: {counts}, "
        f"local_dim: {bank.output_dim}, trainable: {trainable}"
    )
    return bank


def load_frozen_local_bank_from_checkpoint(args, train_data, checkpoint_path, train_labels=None):
    checkpoint_path = str(checkpoint_path)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"prototype source checkpoint not found: {checkpoint_path}")
    bank = build_local_prototype_bank(args, train_data, train_labels)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    local_state = {}
    for key, value in checkpoint.items():
        if key.startswith("local_bank."):
            local_state[key[len("local_bank.") :]] = value
        elif key in bank.state_dict():
            local_state[key] = value
    if len(local_state) == 0:
        raise KeyError(f"no local_bank parameters found in checkpoint: {checkpoint_path}")
    incompatible = bank.load_state_dict(local_state, strict=False)
    for parameter in bank.parameters():
        parameter.requires_grad = False
    bank.eval()
    print(
        "prototype bank | loaded_from_checkpoint: {}, missing: {}, unexpected: {}, frozen: True".format(
            checkpoint_path,
            len(incompatible.missing_keys),
            len(incompatible.unexpected_keys),
        )
    )
    return bank


def initialize_local_bank(args, train_data, train_labels=None):
    checkpoint_path = getattr(args, "prototype_source_checkpoint", "")
    if checkpoint_path:
        return load_frozen_local_bank_from_checkpoint(args, train_data, checkpoint_path, train_labels)
    return build_local_prototype_bank(args, train_data, train_labels)


def extract_univariate_prototype_candidates(local_bank):
    if local_bank is None or getattr(local_bank, "mode", None) != "univariate":
        raise NotImplementedError("Automatic prototype search currently supports univariate prototype banks only.")
    candidates = []
    for scale_idx, (prototypes, length) in enumerate(zip(local_bank.prototype_bank, local_bank.prototype_lengths)):
        proto_tensor = prototypes.detach().cpu()
        if proto_tensor.ndim == 3:
            for channel_idx in range(proto_tensor.shape[0]):
                for proto_idx in range(proto_tensor.shape[1]):
                    candidates.append(
                        {
                            "candidate_id": len(candidates),
                            "scale": scale_idx,
                            "length": int(length),
                            "channel": int(channel_idx),
                            "prototype_index": int(proto_idx),
                            "tensor": proto_tensor[channel_idx, proto_idx].clone(),
                        }
                    )
        else:
            channel_ids = local_bank.prototype_channels[scale_idx].detach().cpu()
            for proto_idx in range(proto_tensor.shape[0]):
                candidates.append(
                    {
                        "candidate_id": len(candidates),
                        "scale": scale_idx,
                        "length": int(length),
                        "channel": int(channel_ids[proto_idx].item()),
                        "prototype_index": int(proto_idx),
                        "tensor": proto_tensor[proto_idx].clone(),
                    }
                )
    return candidates


def _candidate_features_for_group(x, candidates):
    length = int(candidates[0]["length"])
    channel_ids = torch.tensor([candidate["channel"] for candidate in candidates], dtype=torch.long)
    prototypes = torch.stack([candidate["tensor"] for candidate in candidates], dim=0).float()
    seq = x[:, channel_ids, :]
    windows = seq.unfold(dimension=2, size=length, step=1).contiguous()
    dist = (windows - prototypes.unsqueeze(0).unsqueeze(2)).pow(2).mean(dim=-1)
    return (-dist.amin(dim=2)).cpu()


def compute_candidate_feature_matrix(x, candidates):
    groups = {}
    for idx, candidate in enumerate(candidates):
        groups.setdefault((candidate["length"], candidate["channel"]), []).append((idx, candidate))
    features = torch.empty((x.shape[0], len(candidates)), dtype=torch.float32)
    for group_items in groups.values():
        group_candidates = [candidate for _, candidate in group_items]
        group_features = _candidate_features_for_group(x, group_candidates)
        for local_idx, (global_idx, _) in enumerate(group_items):
            features[:, global_idx] = group_features[:, local_idx]
    return features.numpy()


def train_shapelet_probe(x_train, y_train):
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, multi_class="auto", solver="lbfgs"),
    )
    clf.fit(x_train, y_train)
    return clf


def rank_prototype_candidates(train_x, train_y, val_x, val_y, candidates, return_features=False):
    train_features = compute_candidate_feature_matrix(train_x, candidates)
    val_features = compute_candidate_feature_matrix(val_x, candidates)
    ranking = []
    y_train_np = train_y.numpy()
    y_val_np = val_y.numpy()
    for idx, candidate in enumerate(candidates):
        clf = train_shapelet_probe(train_features[:, [idx]], y_train_np)
        val_pred = clf.predict(val_features[:, [idx]])
        ranking.append(
            {
                **candidate,
                "val_accuracy": float(accuracy_score(y_val_np, val_pred)),
                "val_macro_f1": float(f1_score(y_val_np, val_pred, average="macro")),
            }
        )
    ranking.sort(key=lambda item: (item["val_accuracy"], item["val_macro_f1"]), reverse=True)
    if return_features:
        return ranking, train_features
    return ranking


def evaluate_feature_bank_group(train_features, val_features, test_features, train_y, val_y, test_y):
    clf = train_shapelet_probe(train_features, train_y.numpy())
    val_pred = clf.predict(val_features)
    test_pred = clf.predict(test_features)
    return {
        "val_accuracy": float(accuracy_score(val_y.numpy(), val_pred)),
        "val_macro_f1": float(f1_score(val_y.numpy(), val_pred, average="macro")),
        "test_accuracy": float(accuracy_score(test_y.numpy(), test_pred)),
        "test_macro_f1": float(f1_score(test_y.numpy(), test_pred, average="macro")),
    }


def _greedy_select_by_corr(ranking, train_features, topk, corr_threshold):
    selected = []
    selected_columns = []
    for item in ranking:
        column = train_features[:, int(item["candidate_id"])]
        if np.std(column) < 1e-8:
            continue
        keep = True
        for prev_column in selected_columns:
            corr = np.corrcoef(column, prev_column)[0, 1]
            if np.isnan(corr):
                corr = 0.0
            if abs(corr) >= corr_threshold:
                keep = False
                break
        if keep:
            selected.append(item)
            selected_columns.append(column)
        if len(selected) >= topk:
            break
    return selected


def deduplicate_ranked_candidates(ranking, train_features, corr_threshold=0.9, min_keep=1):
    min_keep = min(max(int(min_keep), 0), len(ranking))
    corr_threshold = float(corr_threshold)
    if min_keep <= 0:
        return [], None
    if corr_threshold >= 1.0:
        return list(ranking), 1.0

    selected = _greedy_select_by_corr(ranking, train_features, topk=len(ranking), corr_threshold=corr_threshold)
    if len(selected) >= min_keep:
        return selected, corr_threshold

    relax_grid = list(np.linspace(corr_threshold, 0.999, num=30))
    relax_grid.append(1.0)
    best_selected = selected
    best_threshold = corr_threshold
    for threshold in relax_grid[1:]:
        candidate_selected = _greedy_select_by_corr(ranking, train_features, topk=len(ranking), corr_threshold=float(threshold))
        if len(candidate_selected) > len(best_selected):
            best_selected = candidate_selected
            best_threshold = float(threshold)
        if len(candidate_selected) >= min_keep:
            return candidate_selected, float(threshold)
    return best_selected, best_threshold


def build_selected_shapelet_bank(args, selected_candidates):
    bank = TSmodels.SelectedShapeletBank(
        c_in=args.channel,
        seq_len=args.time_step,
        selected_shapelets=selected_candidates,
        similarity=args.prototype_similarity,
        sharpness_init=args.prototype_sharpness_min,
        sharpness_min=args.prototype_sharpness_min,
        sharpness_max=args.prototype_sharpness_max,
    ).to(args.device)
    print(
        "selected shapelet bank | num_selected: {}, lengths: {}, local_dim: {}".format(
            len(selected_candidates), bank.prototype_lengths, bank.output_dim
        )
    )
    return bank


def load_cached_shapelet_candidates(args, topk_per_channel):
    cache_path = (pathlib.Path(args.sc_path) / args.dataset).with_suffix(".pkl")
    if not cache_path.exists():
        raise FileNotFoundError(f"cached shapelet file not found: {cache_path}")
    with open(cache_path, "rb") as f:
        loaded_info = pickle.load(f)
    selected = []
    for channel_idx in range(args.channel):
        info = loaded_info[channel_idx]
        shapelets = info["shapelets_"][:topk_per_channel]
        for proto_idx, shapelet in enumerate(shapelets):
            selected.append(
                {
                    "candidate_id": len(selected),
                    "scale": -1,
                    "length": int(len(shapelet)),
                    "channel": int(channel_idx),
                    "prototype_index": int(proto_idx),
                    "tensor": torch.tensor(shapelet, dtype=torch.float32),
                }
            )
    print(f"loaded cached shapelets from {cache_path}, topk_per_channel={topk_per_channel}, total={len(selected)}")
    return selected


def search_and_select_prototypes(args, teacher, data_sets):
    candidates = extract_univariate_prototype_candidates(teacher.local_bank)
    ranking, train_features = rank_prototype_candidates(
        train_x=data_sets["train"].data.cpu(),
        train_y=data_sets["train"].target.cpu(),
        val_x=data_sets["val"].data.cpu(),
        val_y=data_sets["val"].target.cpu(),
        candidates=candidates,
        return_features=True,
    )
    compare_topn = min(int(getattr(args, "prototype_compare_topn", 180)), len(ranking))
    if compare_topn > 0:
        val_features = compute_candidate_feature_matrix(data_sets["val"].data.cpu(), candidates)
        test_features = compute_candidate_feature_matrix(data_sets["test"].data.cpu(), candidates)
        prototype_top_indices = [int(item["candidate_id"]) for item in ranking[:compare_topn]]
        prototype_metrics = evaluate_feature_bank_group(
            train_features[:, prototype_top_indices],
            val_features[:, prototype_top_indices],
            test_features[:, prototype_top_indices],
            data_sets["train"].target.cpu(),
            data_sets["val"].target.cpu(),
            data_sets["test"].target.cpu(),
        )
        print(
            "prototype-only eval | topn={} | val_acc {:.4f} | val_f1 {:.4f} | test_acc {:.4f} | test_f1 {:.4f}".format(
                compare_topn,
                prototype_metrics["val_accuracy"],
                prototype_metrics["val_macro_f1"],
                prototype_metrics["test_accuracy"],
                prototype_metrics["test_macro_f1"],
            )
        )
        try:
            cached_total = compare_topn
            cached_per_channel = max(1, int(np.ceil(cached_total / max(args.channel, 1))))
            cached_candidates = load_cached_shapelet_candidates(args, cached_per_channel)[:cached_total]
            cached_train_features = compute_candidate_feature_matrix(data_sets["train"].data.cpu(), cached_candidates)
            cached_val_features = compute_candidate_feature_matrix(data_sets["val"].data.cpu(), cached_candidates)
            cached_test_features = compute_candidate_feature_matrix(data_sets["test"].data.cpu(), cached_candidates)
            cached_metrics = evaluate_feature_bank_group(
                cached_train_features,
                cached_val_features,
                cached_test_features,
                data_sets["train"].target.cpu(),
                data_sets["val"].target.cpu(),
                data_sets["test"].target.cpu(),
            )
            print(
                "cached-shapelet eval | path {} | total={} | val_acc {:.4f} | val_f1 {:.4f} | test_acc {:.4f} | test_f1 {:.4f}".format(
                    (pathlib.Path(args.sc_path) / args.dataset).with_suffix(".pkl"),
                    len(cached_candidates),
                    cached_metrics["val_accuracy"],
                    cached_metrics["val_macro_f1"],
                    cached_metrics["test_accuracy"],
                    cached_metrics["test_macro_f1"],
                )
            )
        except Exception as exc:
            print(f"cached-shapelet eval skipped | reason: {exc}")
    topk = min(int(args.prototype_search_topk), len(ranking))
    corr_threshold = float(getattr(args, "prototype_search_dedup_corr", 0.9))
    dedup_keep = int(getattr(args, "prototype_search_dedup_keep", 0) or 0)
    dedup_keep = max(topk, dedup_keep) if dedup_keep > 0 else topk
    deduped_ranking, used_threshold = deduplicate_ranked_candidates(
        ranking, train_features, corr_threshold=corr_threshold, min_keep=dedup_keep
    )
    selected = deduped_ranking[:topk]
    print(
        "prototype search de-duplicated ranked pool from {} to {} candidates (dedup_keep={}, target topk={}, start_corr_threshold={:.3f}, used_corr_threshold={:.3f})".format(
            len(ranking), len(deduped_ranking), dedup_keep, topk, corr_threshold, used_threshold if used_threshold is not None else corr_threshold
        )
    )
    if len(selected) < topk:
        print("prototype search note | de-dup removed enough correlated candidates that fewer than topk remained.")
    if len(selected) > 0:
        val_features = compute_candidate_feature_matrix(data_sets["val"].data.cpu(), candidates)
        test_features = compute_candidate_feature_matrix(data_sets["test"].data.cpu(), candidates)
        selected_indices = [int(item["candidate_id"]) for item in selected]
        selected_metrics = evaluate_feature_bank_group(
            train_features[:, selected_indices],
            val_features[:, selected_indices],
            test_features[:, selected_indices],
            data_sets["train"].target.cpu(),
            data_sets["val"].target.cpu(),
            data_sets["test"].target.cpu(),
        )
        print(
            "selected-topk prototype eval | topk={} | val_acc {:.4f} | val_f1 {:.4f} | test_acc {:.4f} | test_f1 {:.4f}".format(
                len(selected),
                selected_metrics["val_accuracy"],
                selected_metrics["val_macro_f1"],
                selected_metrics["test_accuracy"],
                selected_metrics["test_macro_f1"],
            )
        )
    for rank_idx, item in enumerate(selected[: min(10, len(selected))], start=1):
        print(
            "rank {} | len {} | ch {} | proto {} | val_acc {:.4f} | val_f1 {:.4f}".format(
                rank_idx,
                item["length"],
                item["channel"],
                item["prototype_index"],
                item["val_accuracy"],
                item["val_macro_f1"],
            )
        )
    return selected, ranking


def classwise_feature_means(features, labels, num_classes):
    means = []
    for cls_idx in range(num_classes):
        cls_mask = labels == cls_idx
        if cls_mask.any():
            means.append(features[cls_mask].mean(dim=0))
        else:
            means.append(torch.zeros(features.shape[1], device=features.device, dtype=features.dtype))
    return torch.stack(means, dim=0)


def compute_real_local_stats(model, data_loader, args):
    if not hasattr(model, "local_embed"):
        raise AttributeError("Model does not expose local embeddings.")
    total = torch.zeros(args.num_classes, model.local_dim, device=args.device)
    counts = torch.zeros(args.num_classes, device=args.device)
    model.eval()
    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(args.device)
            y = y.to(torch.long).to(args.device)
            local_features = model.local_embed(x)
            total.index_add_(0, y, local_features)
            counts.index_add_(0, y, torch.ones_like(y, dtype=total.dtype))
    counts = counts.clamp_min(1.0).unsqueeze(1)
    return total / counts


def feature_alignment_loss(features, labels, target_stats, num_classes):
    class_means = classwise_feature_means(features, labels, num_classes)
    active_classes = torch.unique(labels)
    return F.mse_loss(class_means[active_classes], target_stats[active_classes])


def set_local_sharpness(model, progress):
    if hasattr(model, "local_bank") and model.local_bank is not None:
        model.local_bank.set_progress(progress)


def get_local_sharpness(model):
    if hasattr(model, "local_bank") and model.local_bank is not None and hasattr(model.local_bank, "sharpness"):
        sharpness = model.local_bank.sharpness
        if isinstance(sharpness, torch.Tensor):
            return float(sharpness.item())
        return float(sharpness)
    return None


def scheduled_value(start, end, progress):
    return float(start) + (float(end) - float(start)) * float(progress)


def resolve_model_motifcond_dir(args, flag):
    motifcond_dir = f"motifcond={args.motifcond}"
    explicit_run_suffix = getattr(args, "run_suffix", "")
    auto_run_suffix = getattr(args, "auto_run_suffix", "")
    run_suffix = explicit_run_suffix or auto_run_suffix
    teacher_run_suffix = getattr(args, "teacher_run_suffix", "")
    if 'teacher' in flag and teacher_run_suffix == "__base__":
        run_suffix = ""
    elif 'teacher' in flag and teacher_run_suffix:
        run_suffix = teacher_run_suffix
    elif 'teacher' in flag and not explicit_run_suffix:
        run_suffix = ""
    if run_suffix:
        motifcond_dir = f"{motifcond_dir}/{run_suffix}"
    return motifcond_dir


def resolve_checkpoint_name(args, flag, requested_model_name):
    checkpoint_name = requested_model_name if isinstance(requested_model_name, str) else str(requested_model_name)
    if 'teacher' not in flag:
        return checkpoint_name
    lambda_shape = getattr(args, "lambda_shape", None)
    lambda_div = getattr(args, "lambda_div", None)
    if lambda_shape is None or lambda_div is None:
        return checkpoint_name
    def format_lambda_token(value):
        value = float(value)
        token = f"{value:.0e}"
        mantissa, exponent = token.split("e")
        exponent = str(int(exponent))
        return f"{mantissa}e{exponent}"

    lambda_shape_token = format_lambda_token(lambda_shape)
    lambda_div_token = format_lambda_token(lambda_div)
    return f"{checkpoint_name}_lshape={lambda_shape_token}_ldiv={lambda_div_token}"


def build_frozen_student_local_bank(args):
    teacher = getattr(args, "teacher", None)
    teacher_bank = getattr(teacher, "local_bank", None) if teacher is not None else None
    source_bank = teacher_bank if teacher_bank is not None else getattr(args, "local_bank", None)
    if source_bank is None:
        return None
    local_bank = copy.deepcopy(source_bank).to(args.device)
    local_bank.eval()
    for param in local_bank.parameters():
        param.requires_grad = False
    return local_bank

def build_model(args, data_loaders, flag, specify_model=None):
    requested_model_name = specify_model if specify_model else args.model
    model_name = requested_model_name
    prev_dwnap = getattr(args, "dwnap", None)
    prev_local_bank = getattr(args, "local_bank", None)
    if isinstance(model_name, str) and model_name.startswith("CNNBN_") and model_name != "CNNBN_":
        _, d, w, n, a, p = model_name.split("_", 5)
        args.dwnap = "_".join([d, w, n, a, p])
        model_name = "CNNBN_"
    print(f"buiding a {model_name}-{flag} model")
    use_shapelet_model = (
        args.motifcond == 1
        and not ('stu' in flag and getattr(args, "force_plain_student", 0))
        and not ('teacher_rand' in flag and getattr(args, "force_plain_student", 0))
    )
    if 'stu' in flag and use_shapelet_model:
        args.local_bank = build_frozen_student_local_bank(args)
        if args.local_bank is not None:
            teacher_bank = getattr(getattr(args, "teacher", None), "local_bank", None)
            is_frozen = all(not param.requires_grad for param in args.local_bank.parameters())
            initialized_from_teacher_bank = teacher_bank is not None
            bank_source = "teacher_bank" if initialized_from_teacher_bank else "preloaded_bank"
            print(
                "student local_bank | initialized_from: {}, initialized_from_teacher_bank: {}, frozen: {}, shared_with_teacher: {}".format(
                    bank_source,
                    initialized_from_teacher_bank,
                    is_frozen,
                    args.local_bank is teacher_bank,
                )
            )
    if use_shapelet_model:
        model = TSmodels.get_network(args, model_name, 'sl').to(args.device)
    else:
        model = TSmodels.get_network(args, model_name).to(args.device)
    args.local_bank = prev_local_bank
    folder_name = Path("model_dict/")
    motifcond_dir = resolve_model_motifcond_dir(args, flag)
    checkpoint_name = resolve_checkpoint_name(args, flag, requested_model_name)
    path = folder_name / model_name / args.dataset / motifcond_dir / flag / f"{checkpoint_name}.pth"
    if 'teacher' in flag and args.teacher_pretrain and path.exists() and not ('rand' in flag):
        print('using pretrained teacher')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Start training a {} model...\n--------------".format(flag))
        # train $flag model
        lr = args.lr_teacher if 'teacher' in flag and not 'rand' in flag else args.lr_stu
        print(f'training {flag}, lr: {lr}')
        # teacher_optim = torch.optim.SGD(model.parameters(), lr=lr)
        teacher_optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        teacher_optim.zero_grad()
        time0 = time.time()
        train_key = 'train' if 'teacher' in flag else 'train_syn'
        num_epochs = args.ttrain_epochs if 'teacher' in flag else args.strain_epochs
        warmup_epochs = int(getattr(args, "warmup_epochs", 0) or 0)
        warmup_epochs = max(0, min(warmup_epochs, max(num_epochs - 1, 0)))
        print(f"training schedule | epochs: {num_epochs}, warmup_epochs: {warmup_epochs}, base_lr: {lr}")
        lr_scheduler = lr_cosine_policy(lr, warmup_epochs, num_epochs)
        if 'teacher' in flag or getattr(args, "force_ce_student", 0):
            train_loss_type = 'CE'
        else:
            train_loss_type = 'KL'
        if getattr(args, "benchmark_train_only", 0):
            epoch_times = []
            if torch.cuda.is_available() and str(args.device).startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(args.device)
            for e in range(num_epochs):
                epoch_time0 = time.time()
                set_local_sharpness(model, e / max(num_epochs - 1, 1))
                lr_scheduler(teacher_optim, e, e)
                model.train()
                train_loss, _, train_loss_breakdown = one_epoch_train(
                    'train',
                    data={'data_loader':data_loaders[train_key], 'model_name' : args.model},
                    net=model,
                    optimizer=teacher_optim,
                    loss_type=train_loss_type,
                    args=args,
                )
                epoch_time = time.time() - epoch_time0
                epoch_times.append(epoch_time)
                train_breakdown_str = format_train_loss_breakdown(train_loss_breakdown)
                print("Epoch: {}\tTrain Loss : {:.6f}{}\tCost : {:.3f}s".format(e, train_loss, train_breakdown_str, epoch_time))
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), path)
            total_time = float(sum(epoch_times))
            avg_epoch_time = total_time / max(len(epoch_times), 1)
            if torch.cuda.is_available() and str(args.device).startswith("cuda"):
                peak_mem_mib = torch.cuda.max_memory_allocated(args.device) / 1024 / 1024
                print("benchmark_peak_train_mem_mib={:.2f}".format(peak_mem_mib))
            print("benchmark_total_train_time_sec={:.6f}".format(total_time))
            print("benchmark_avg_epoch_time_sec={:.6f}".format(avg_epoch_time))
            print("{} model saved to {}".format(flag, path))
            if prev_dwnap is not None:
                args.dwnap = prev_dwnap
            return model, float("nan")
        best_test_loss = float("inf")
        best_metric = None
        best_e = None
        for e in range(num_epochs):
            set_local_sharpness(model, e / max(num_epochs - 1, 1))
            lr_scheduler(teacher_optim, e, e)
            model.train()
            train_loss, train_metrics, train_loss_breakdown = one_epoch_train('train', data={'data_loader':data_loaders[train_key], 'model_name' : args.model}, net = model, optimizer=teacher_optim, loss_type=train_loss_type, args = args)
            with torch.no_grad():
                set_local_sharpness(model, 1.0)
                model.eval()
                test_loss, test_metrics = one_epoch_test('test', data={'data_loader':data_loaders['test'], 'model_name' : args.model}, net = model, loss_type='CE', args = args)
                val_loss, val_metrics = one_epoch_test('val', data={'data_loader':data_loaders['val'], 'model_name' : args.model}, net = model, loss_type='CE', args = args)
            sharpness = get_local_sharpness(model)
            train_str, test_str = 'Epoch: {}\tTrain Loss : {:.6f}\t'.format(e, train_loss), 'Epoch: {}\tTest Loss : {:.6f}\t'.format(e, test_loss)
            val_str = 'Epoch: {}\tVal Loss : {:.6f}\t'.format(e, val_loss)
            if sharpness is not None:
                train_str += 'Sharpness: {:.4f}\t'.format(sharpness)
                test_str += 'Sharpness: {:.4f}\t'.format(sharpness)
                val_str += 'Sharpness: {:.4f}\t'.format(sharpness)
            train_str += format_train_loss_breakdown(train_loss_breakdown)
            for k in train_metrics.keys():
                # print(k, train_metrics[k].compute())
                train_str += '{}: {:.4f}, '.format(k, train_metrics[k].compute())
                test_str += '{}: {:.4f}, '.format(k, test_metrics[k].compute())
                val_str += '{}: {:.4f}, '.format(k, val_metrics[k].compute())
            print(train_str)
            print(test_str)
            if e % 10 == 0:
                print(val_str)
            print("Cost : {:.3f}s".format(time.time()-time0))
            time0 = time.time()
            if test_loss < best_test_loss:
                best_test_loss = test_loss
                best_metric = test_metrics
                best_e = e
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), path)
        print("{} model best test metrics:{} at epoch {}".format(flag, [(k,v.compute().item()) for (k,v) in best_metric.items()], best_e))
        print("{} model saved to {}".format(flag, path))
    #----load best model----#
    checkpoint = torch.load(path, map_location=args.device, weights_only=True)
    model_state = model.state_dict()
    compatible_state = {
        key: value for key, value in checkpoint.items()
        if key in model_state
        and model_state[key].shape == value.shape
        and not ('stu' in flag and key.startswith("local_bank."))
    }
    missing_keys = [key for key in model_state.keys() if key not in compatible_state]
    unexpected_keys = [key for key in checkpoint.keys() if key not in compatible_state]
    if missing_keys or unexpected_keys:
        print(
            "checkpoint compatibility | missing: {}, unexpected: {}".format(
                len(missing_keys), len(unexpected_keys)
            )
        )
    model.load_state_dict(compatible_state, strict=False)
    if getattr(args, "benchmark_train_only", 0):
        if prev_dwnap is not None:
            args.dwnap = prev_dwnap
        return model, float("nan")
    with torch.no_grad():
        set_local_sharpness(model, 1.0)
        model.eval()
        val_loss, val_metrics = one_epoch_test('val', data={'data_loader':data_loaders['val'], 'model_name' : args.model}, net=model, loss_type='CE', args = args)
        print("{} model val metrics: {}".format(flag, [(k,v.compute().item()) for (k,v) in val_metrics.items()]))
    if prev_dwnap is not None:
        args.dwnap = prev_dwnap
    return model, val_metrics['Accuracy'].compute().item()

def format_train_loss_breakdown(loss_breakdown):
    if not loss_breakdown:
        return ""
    parts = []
    if "ce" in loss_breakdown:
        parts.append("CE: {:.6f}".format(loss_breakdown["ce"]))
    if "shape" in loss_breakdown:
        parts.append("Shape: {:.6f}".format(loss_breakdown["shape"]))
    if "div" in loss_breakdown:
        parts.append("Div: {:.6f}".format(loss_breakdown["div"]))
    return "\t" + "\t".join(parts) if parts else ""


def one_epoch_train(mode, data, net, optimizer, loss_type, args, texture=False):
    if loss_type == 'CE':
        criterion = nn.CrossEntropyLoss()
    elif loss_type == 'KL':
        criterion = nn.KLDivLoss(reduction='batchmean')
    else:
       raise TypeError('Loss Type for train must be CE or KL') 
    loss_avg, num_b = 0, 0
    ce_loss_avg, shape_loss_avg, div_loss_avg = 0, 0, 0
    net = net.to(args.device)
    net.train()
    data_loader,  model_name = data['data_loader'], data['model_name']
    use_metrics = not getattr(args, "benchmark_train_only", 0)
    metrics = build_multiclass_metrics(args.num_classes) if use_metrics else {}
    for met in metrics.values():
        met.to(args.device)
    inputaug_list = list(args.inputaug.split('_'))
    optimizer.zero_grad()
    for idx, batch in enumerate(data_loader):
        if len(batch) == 3:
            x, y, y_soft_saved = batch
            y_soft_saved = y_soft_saved.to(args.device)
        else:
            x, y = batch
            y_soft_saved = None
        x = x.to(args.device)
        y = y.to(torch.long).to(args.device)
        for inputaug in inputaug_list:
            x_aug = Input_Augmentation(x, inputaug, args)
            y_pred = net(x_aug)
            if loss_type == 'CE':
                loss_ce = criterion(y_pred, y)
                loss = loss_ce
                loss_shape = torch.zeros((), device=args.device)
                loss_div = torch.zeros((), device=args.device)
                if hasattr(net, "local_bank") and net.local_bank is not None:
                    loss_shape = args.lambda_shape * net.local_bank.shape_consistency_loss(x_aug)
                    loss_div = args.lambda_div * net.local_bank.diversity_loss()
                    loss = loss + loss_shape + loss_div
            elif loss_type == 'KL':
                y_pred_log_prob = torch.log_softmax(y_pred / args.temperature, dim=-1)
                if y_soft_saved is not None:
                    y_soft_prob = y_soft_saved
                else:
                    y_soft_prob = torch.softmax(args.teacher(x_aug).detach() / args.temperature, dim=-1)
                loss = criterion(y_pred_log_prob, y_soft_prob)
                loss_ce = loss
                loss_shape = torch.zeros((), device=args.device)
                loss_div = torch.zeros((), device=args.device)
            else:
                raise TypeError('Loss Type is not CrossEntropyLoss') 
            loss_avg += loss.item()
            n_b = y.shape[0]
            num_b += n_b
            ce_loss_avg += loss_ce.item()
            shape_loss_avg += loss_shape.item()
            div_loss_avg += loss_div.item()
            if use_metrics:
                prob = F.softmax(y_pred, dim=1)
                for k, met in metrics.items():
                    met.update(prob, y)
            loss = loss / len(inputaug_list)
            loss.backward()
        if args.gradient_accumulation_steps > 1:
            loss = loss / args.gradient_accumulation_steps
        if (idx + 1) % args.gradient_accumulation_steps == 0 or idx == len(data_loader) - 1:
            optimizer.step()
            optimizer.zero_grad()
    loss_avg = loss_avg / num_b
    loss_breakdown = {
        "ce": ce_loss_avg / num_b,
        "shape": shape_loss_avg / num_b,
        "div": div_loss_avg / num_b,
    }
    return loss_avg, metrics, loss_breakdown

def one_epoch_test(mode, data, net, loss_type, args):
    if loss_type == 'CE':
        criterion = nn.CrossEntropyLoss()
    else:
        raise TypeError('Loss Type for test must be CrossEntropyLoss') 
    loss_avg, num_b = 0, 0
    net = net.to(args.device)
    net.eval()
    data_loader,  model_name = data['data_loader'], data['model_name']
    metrics = build_multiclass_metrics(args.num_classes)
    for met in metrics.values():
        met.to(args.device)
    for idx, (x, y) in enumerate(data_loader):
        x = x.to(args.device)
        y = y.to(torch.long).to(args.device)
        with torch.no_grad():
            y_pred = net(x)
        loss = criterion(y_pred, y)
        n_b = y.shape[0]
        loss_avg += loss.item() * n_b
        prob = F.softmax(y_pred, dim=1)
        # print(prob)
        # print(MSE, RMSE, MAE, MAPE)
        for k, met in metrics.items():
            met.update(prob, y)
        num_b += n_b
    loss_avg /= num_b
    return loss_avg, metrics

# def one_epoch(mode, data, net, local_bank, optimizer, loss_type, args, texture=False):
    # if loss_type == 'CE':
        # criterion = nn.CrossEntropyLoss()
    # elif loss_type == 'KL':
        # criterion = nn.KLDivLoss(reduction='batchmean')
    # else:
       # raise TypeError('Loss Type is not CrossEntropyLoss') 
    # loss_avg, num_b = 0, 0
    # net = net.to(args.device)
    # data_loader,  model_name = data['data_loader'], data['model_name']
    # net.train() if 'train' in mode else net.eval()
    # metrics = {
        # 'Accuracy':torcheval.metrics.MulticlassAccuracy(),
        # 'Precision':torcheval.metrics.MulticlassPrecision(num_classes = args.num_classes, average = 'macro'),
        # 'Recall':torcheval.metrics.MulticlassRecall(num_classes = args.num_classes, average = 'macro'),
        # 'F1':torcheval.metrics.MulticlassF1Score(num_classes = args.num_classes, average = 'macro'),
        # 'AUROC':torcheval.metrics.MulticlassAUROC(num_classes = args.num_classes, average = 'macro'),
        # 'AUPRC':torcheval.metrics.MulticlassAUPRC(num_classes = args.num_classes, average = 'macro')
    # }
    # for met in metrics.values():
        # met.to(args.device)
    # inputaug_list = list(args.inputaug.split('_'))
    # optimizer.zero_grad()
    # for idx, (x, y) in enumerate(data_loader):
        # x = x.to(args.device)
        # y = y.to(torch.long).to(args.device)
        # for inputaug in inputaug_list:
            # if 'train' in mode:
                # x_aug = Input_Augmentation(x, inputaug, args)
                # y_pred = net(x_aug)
            # else:
                # with torch.no_grad():
                    # y_pred = net(x)
            # if loss_type == 'CE':
                # loss = criterion(y_pred, y)
            # elif loss_type == 'KL':
                # y_pred_prob = torch.softmax(y_pred, dim=-1)
                # with torch.no_grad():
                    # y_soft = args.teacher(x_aug)
                    # y_soft_prob = torch.softmax(y_soft, dim=-1)
                # loss = criterion(torch.log(y_pred_prob), y_soft_prob)
            # else:
                # raise TypeError('Loss Type is not CrossEntropyLoss') 
            # n_b = y.shape[0]
            # loss_avg += loss.item() * n_b
            # prob = F.softmax(y_pred, dim=1)
            # # print(prob)
            # # print(MSE, RMSE, MAE, MAPE)
            # for k, met in metrics.items():
                # met.update(prob, y)
            # num_b += n_b
            # if('train' in mode):
                # loss = loss / len(inputaug)
                # if args.gradient_accumulation_steps > 1:
                    # loss = loss / args.gradient_accumulation_steps
                # loss = loss / len(inputaug_list)
                # optimizer.zero_grad()
                # loss.backward()
                # optimizer.step()
    # loss_avg /= num_b
    # return loss_avg, metrics

def Input_Augmentation(X, inputaug, args):
    if (inputaug == 'raw'):
        return X
    if (inputaug == 'weak1'):
        return Augment.scaling(X, args)
    if (inputaug == 'weak2'):
        return Augment.jitter(X, args)
    if (inputaug == 'strong'):
        return Augment.jitter(Augment.scaling(X, args), args)
    if (inputaug == 'slweak1'):
        return Augment.sl_invariant_scale(X, args)
    if (inputaug == 'slweak2'):
        return Augment.sl_invariant_jitter(X, args)
    if (inputaug == 'slstrong'):
        return Augment.sl_invariant_jitter(Augment.sl_invariant_scale(X, args), args)

def get_images_clustering(c, n):
        all_imgaes = torch.tensor(data_devided['train']['samples'][indices_class[c]]).to(torch.float).to(args.device)
        temp_model = args.model
        args.model = 'CNNBN'
        net_temp = TSmodels.get_network(args).to(args.device)
        args.model = temp_model
        print(all_imgaes.shape)
        embeddings = net_temp.embed(all_imgaes)
        kmeans = KMeans(n_clusters=args.spc, mode='euclidean', verbose=1)
        labels = kmeans.fit_predict(embeddings)
        centers = kmeans.centroids
        
        dis_mat_torch = torch.cdist(centers,embeddings,p=2)
        clustered_images = all_imgaes[torch.argmin(dis_mat_torch,dim=1)]
        return clustered_images

class TsDataset():
    def __init__(self, data_folder, args, flag, specify_spc=None):
        self.data = []
        self.target = []
        self.soft_target = []
        subset_sampling = getattr(args, "subset_sampling", "head")
        for c in range(args.num_classes):
            file_path = data_folder + "/" + args.classes[c] + '.npy'
            x = torch.FloatTensor(np.load(file_path))
            y = torch.IntTensor([c] * x.shape[0])
            soft_path = data_folder + "/" + args.classes[c] + '_soft.npy'
            soft = None
            if os.path.exists(soft_path):
                soft = torch.FloatTensor(np.load(soft_path))
            if args.mspc or specify_spc:
                if specify_spc:
                    if subset_sampling == "random":
                        idxs = torch.randperm(x.shape[0])[: specify_spc]
                        self.data.append(x[idxs])
                        self.target.append(y[idxs])
                        if soft is not None:
                            self.soft_target.append(soft[idxs])
                    else:
                        self.data.append(x[: specify_spc])
                        self.target.append(y[: specify_spc])
                        if soft is not None:
                            self.soft_target.append(soft[: specify_spc])
                else: # args.mspc
                    idxs = torch.randperm(x.shape[0])[: args.mspc]
                    self.data.append(x[idxs])
                    self.target.append(y[idxs])
                    if soft is not None:
                        self.soft_target.append(soft[idxs])
            else:
                self.data.append(x)
                self.target.append(y)
                if soft is not None:
                    self.soft_target.append(soft)
        self.data = torch.cat(self.data)
        self.target = torch.cat(self.target)
        self.soft_target = torch.cat(self.soft_target) if len(self.soft_target) > 0 else None
        if flag == 'train':
            # check for class imbalance
            class_distribution = Counter(self.target.numpy())
            min_class_size = min(class_distribution.values())
            max_class_size = max(class_distribution.values())
            imbalance_ratio = min_class_size / max_class_size
            imbalance_threshold = args.imbalance_ratio
            # Flag to indicate whether resampling was done
            resampling_done = False
            # Initialize resampled data with original data
            data_resampled, target_resampled = self.data, self.target
            if imbalance_ratio < imbalance_threshold:
                print("Class imbalance detected. Applying RandomOverSampler...")
                sample_num, channels, features = self.data.shape
                data_np = self.data.reshape(sample_num, -1).cpu().numpy()
                target_np = self.target.cpu().numpy()
                if RandomOverSampler is not None:
                    ros = RandomOverSampler(random_state=0)
                    data_np, target_np = ros.fit_resample(data_np, target_np)
                else:
                    data_np, target_np = random_oversample_numpy(data_np, target_np, random_state=0)
                resampling_done = True
                self.data = torch.from_numpy(data_np.reshape(data_np.shape[0], channels, features))
                self.target = torch.from_numpy(target_np)
                self.soft_target = None
                print(f"resampled train data. imbalance_ratio is {imbalance_ratio}")
        if args.norm:
            if args.norm_info == None:
                args.norm_info = {}
                args.norm_info['mean'], args.norm_info['std'] = [stat.unsqueeze(0).unsqueeze(2) for stat in self.mean_std2(self.data)]
            self.data = self.mean_std_transform(args.norm_info['mean'], args.norm_info['std'])
            
    def mean_std_transform(self, mean, std):
        return (self.data - mean) / std
    
    def mean_std1(self, data):
        m_len = torch.mean(data, axis=2)
        mean = torch.mean(m_len, axis=0)

        s_len = torch.std(data, axis=2)
        std = torch.max(s_len, axis=0)
        return mean, std
    
    def mean_std2(self, data):
        mean = torch.mean(data, axis=(0, 2)) 
        std = torch.std(data, axis=(0, 2))
        return mean, std

    def __getitem__(self, index):
        return self.data[index], self.target[index]

    def __len__(self):
        return len(self.target)
    

class BNFeatureHook():
    def __init__(self, module):
        self.hook = module.register_forward_hook(self.hook_fn)

    def hook_fn(self, module, input, output):
        input = input[0]
        if len(input.shape) == 2:
            input = input.unsqueeze(2) # 改成 （N, C, 1）
        nch = input.shape[1]
        mean = input.mean([0, 2])
        var = input.permute(1, 0, 2).contiguous().reshape([nch, -1]).var(1, unbiased=False)
        r_feature = torch.norm(module.running_var.data - var, p=2) + torch.norm(module.running_mean.data - mean, p=2)
        self.r_feature = r_feature

    def close(self):
        self.hook.remove()

def get_continuous_losses(inputs):
    diff = inputs[:, :, :-1] - inputs[:, :, 1:]
    loss_var_l2 = torch.norm(diff) 
    return loss_var_l2

def cal_dist(args, x_base, x):
    dist_mat = []
    for si in args.shapelets_info:
        seg = x_base[int(si[0]), int(si[5]), int(si[1]):int(si[2])]
        st = max(int(si[1]) - args.window_size, 0)
        ed = st + int(si[2]) - int(si[1])
        min_dist = torch.ones(x.shape[0]) * 100
        while ed <= args.time_step and ed <= si[2] + args.window_size:
            min_dist = torch.min(torch.norm(x[:, int(si[5]), st: ed] - seg, dim=-1)/(torch.norm(x[:, int(si[5]), st: ed] + torch.norm(seg))), min_dist)
            st += 2
            ed += 2
        dist_mat.append(min_dist)
    dist_mat = torch.stack(dist_mat, dim=-1)
    return dist_mat

import pathlib
import pickle
import inspect

try:
    from pyts.transformation import ShapeletTransform
except Exception:
    ShapeletTransform = None

class ShapeletPyts():
    def __init__(self, args, n_shapelets='auto', criterion='mutual_info',
                 window_sizes='auto', window_steps=None,
                 remove_similar=True, sort=True, verbose=0, random_state=None,
                 n_jobs=None):
        super().__init__()
        if ShapeletTransform is None:
            raise ImportError("pyts is required for legacy ShapeletPyts workflows.")
        self.n_shapelets = n_shapelets
        self.criterion = criterion
        self.window_sizes = window_sizes
        self.window_steps = window_steps
        self.remove_similar = remove_similar
        self.verbose = verbose
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.path = (pathlib.Path(args.sc_path) / args.dataset).with_suffix('.pkl')
        self.sort = True
        self.n_channels = args.channel
        shapelet_init = inspect.signature(ShapeletTransform.__init__)
        shapelet_kwargs = {
            'n_shapelets': self.n_shapelets,
            'criterion': self.criterion,
            'window_sizes': self.window_sizes,
            'window_steps': self.window_steps,
            'remove_similar': self.remove_similar,
            'sort': self.sort,
            'verbose': self.verbose,
            'random_state': self.random_state,
            'n_jobs': self.n_jobs,
            'fit_steps': getattr(args, 'fit_steps', 1),
            'transform_steps': getattr(args, 'transform_steps', 1),
            'obs_window_size': getattr(args, 'obs_window_size', 10),
            'fast': getattr(args, 'fast', 0),
        }
        valid_shapelet_kwargs = {
            key: value for key, value in shapelet_kwargs.items()
            if key in shapelet_init.parameters
        }
        self.models = [ShapeletTransform(**valid_shapelet_kwargs) for i in range(self.n_channels)]
        self.load = False
        self.args = args
    
    def load_shapelets_info(self, n_shapelets, path):
        self.load = True
        with open(path, 'rb') as f:
            self.loaded_info = pickle.load(f)
        num_require = n_shapelets 
        num_saved = self.loaded_info[0]['shapelets_'].shape[0]
        if num_saved < num_require:
            raise AssertionError("requiring shapelets more than saved amount. Regenerate the cached shapelets with a larger saved pool.")
        for i in range(self.n_channels):
            self.models[i].shapelets_ = self.loaded_info[i]['shapelets_'][:n_shapelets]
            self.models[i].indices_ = self.loaded_info[i]['indices_'][:n_shapelets]
            self.models[i].c_ = self.loaded_info[i]['c_'][:n_shapelets]
            self.models[i].scores_ = self.loaded_info[i]['scores_'][:n_shapelets]
        print(f'from {path} load shaplets sucess!')
    
    def return_shapelets_info(self):
        def group_by(shapelets, indices):
            lengths = np.array([len(shapelet) for shapelet in shapelets])
            uniqs = list(set(lengths))
            idxs = np.array([i for i in range(len(shapelets))])
            grouped_idxs = [idxs[lengths == len_i] for len_i in uniqs]
            grouped_shapelets = [torch.from_numpy(np.stack(shapelets[idxs_len_i], axis=0)).to(self.args.device, dtype=torch.float32) for idxs_len_i in grouped_idxs]
            grouped_indices = [torch.from_numpy(np.stack(indices[idxs_len_i], axis=0)).to(self.args.device, dtype=torch.float32) for idxs_len_i in grouped_idxs]
            return grouped_shapelets, grouped_indices
        grouped_shapelets = [group_by(self.models[i].shapelets_, self.models[i].indices_)[0] for i in range(self.n_channels)]
        grouped_indices = [group_by(self.models[i].shapelets_, self.models[i].indices_)[1] for i in range(self.n_channels)]
        return grouped_shapelets, grouped_indices

    def fit_transform_save(self, X, y, path):
        save_dict = {}
        ret = np.zeros((X.shape[0], self.n_channels, self.n_shapelets))
        for i in range(self.n_channels):
            ret[:, i, :] = self.models[i].fit_transform(X[:, i, :], y)
            self.models[i].c_ = y[self.models[i].indices_[:,0]]
            save_dict[i] = {'shapelets_': self.models[i].shapelets_, 'indices_': self.models[i].indices_, 'c_': self.models[i].c_, 'scores_': self.models[i].scores_}
        with open(path, 'wb') as f:
            pickle.dump(save_dict, f)
        return ret
    
    def transform(self, X):
        is_tensor=False
        device=None
        if torch.is_tensor(X):
            is_tensor=True
            device=X.device
            if X.requires_grad:
                X = X.detach()
            X = X.cpu().numpy()
        # ret = np.zeros((X.shape[0], len_once * self.n_channels))
        ret = []
        if self.load:
            for i in range(self.n_channels):
                # ret[:, len_once * i : len_once * (i+1)] = self.models[i]._transform(X[:, i, :])
                ret.append(self.models[i]._transform(X[:, i, :]))
        else:
            for i in range(self.n_channels):
                # ret[:, len_once * i : len_once * (i+1)] = self.models[i].transform(X[:, i, :])
                ret.append(self.models[i].transform(X[:, i, :]))
        if not is_tensor:
            return np.stack(ret, 1)
        return torch.from_numpy(np.stack(ret, 1)).to(device=device, dtype=torch.float32)
    
    def _top_spc2(self, labels, scores, spc): # 不分channel
        label_to_indices = {label: [] for label in range(self.args.num_classes)}
        # 遍历 labels，记录每个标签对应的样本索引
        lab_scr =list(enumerate(zip(labels, scores)))
        lab_scr.sort(reverse=True, key=lambda x: x[1][1])
        for idx, (label, score) in lab_scr:
            if len(label_to_indices[label]) < spc:
                label_to_indices[label].append(idx)
        ret_idxs = np.array([idx for label in range(self.args.num_classes) for idx in label_to_indices[label]])
        return ret_idxs

class differentiable_shapelets():
    def __init__(self, shapelets, indices):
        super().__init__()
        self.shapelets = shapelets # on gpu. grouped by lengths
        self.indices = indices # on cpu 
    
    def transform(self, X, transform_steps=1):
        channels = len(self.shapelets)
        assert channels == X.shape[1]
        ret = []
        for i in range(channels):
            # shapelets, infos for each channel
            shapelets = self.shapelets[i]
            indices = self.indices[i]
            for len_i_shapelets, len_i_infos in zip(shapelets, indices):
                # shapelets, infos for each length
                X_view = X[:, i, :] # (bsz, time_steps)
                windows = X_view.unfold(dimension=1, size=len_i_shapelets.shape[1], step=transform_steps) # (bsz, num_windows, length)
                bsz, num_windows, length = windows.shape
                dists = torch.cdist(windows.reshape(-1, length).unsqueeze(1), len_i_shapelets.unsqueeze(0), p=2) + 1e-6 # (bsz * num_windows, num_shapelets)
                dists = dists.reshape(bsz, num_windows, -1)
                min_dist = dists.min(dim=1)[0] # (bsz, num_shapelets)
                ret.append(min_dist)
        ret = torch.cat(ret, dim=1)
        return ret

        
def lr_cosine_policy(base_lr, warmup_length, epochs):
    def _lr_fn(iteration, epoch):
        if epoch < warmup_length:
            lr = base_lr * (epoch + 1) / warmup_length
        else:
            e = epoch - warmup_length
            es = epochs - warmup_length
            lr = 0.5 * (1 + np.cos(np.pi * e / es)) * base_lr
        return lr

    return lr_policy(_lr_fn) 

def lr_policy(lr_fn):
    def _alr(optimizer, iteration, epoch):
        lr = lr_fn(iteration, epoch)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

    return _alr

        
def random_pairs_of_indices(target, k):
    c = torch.unique(target).tolist()
    c.sort()
    indices = [torch.nonzero(target == i).flatten().tolist() for i in c]
    pairs = []
    for i in range(len(c)):
        pairs += random.sample(indices[i], k)
    pairs = torch.tensor(pairs).reshape(-1, k).transpose(0, 1)
    return pairs        

def cal_mask(num_channels, num_points, args):
    indices_list = [torch.cat(cha, axis=0)[:, 1:3].to(torch.long) for cha in args.local_bank.indices]
    mask = torch.zeros(num_channels, num_points)
    for channel_i in range(num_channels):
        indices = indices_list[channel_i]
        mask_channel_i = torch.zeros(num_points+1, dtype=torch.long)
        mask_channel_i[indices[:, 0]] = 1
        mask_channel_i[indices[:, 1]] = -1
        mask_channel_i = mask_channel_i[:num_points]
        record = 0
        for i in range(len(mask_channel_i)):
            mask_channel_i[i] += record
            record = mask_channel_i[i]
        mask_channel_i = mask_channel_i > 0
        mask[channel_i, mask_channel_i] = 1
    return mask.to(device=args.device, dtype=torch.int32)
    
