# @Time   : 2020/7/21
# @Author : Yupeng Hou
# @Email  : houyupeng@ruc.edu.cn

# UPDATE:
# @Time   : 2021/7/9, 2020/9/17, 2020/8/31, 2021/2/20, 2021/3/1
# @Author : Yupeng Hou, Yushuo Chen, Kaiyuan Li, Haoran Cheng, Jiawei Guan
# @Email  : houyupeng@ruc.edu.cn, chenyushuo@ruc.edu.cn, tsotfsk@outlook.com, chenghaoran29@foxmail.com, guanjw@ruc.edu.cn

# UPDATE:
# @Time   : 2021/12
# @Author : Yong Zheng
# @Notes  : made several changes to adapt it for CARS


"""Create datasets, loaders, history masks and trusted split caches."""

import numpy as np
import copy
import importlib
import os
from deepcarskit.utils.cache import load_cache, save_cache

from deepcarskit.data.dataloader import *
from deepcarskit._vendor.recbole.data.dataloader import TrainDataLoader, NegSampleEvalDataLoader, KnowledgeBasedDataLoader, UserDataLoader
from deepcarskit._vendor.recbole.sampler import KGSampler, Sampler, RepeatableSampler
from deepcarskit._vendor.recbole.utils import ModelType, ensure_dir, get_local_time, set_color
from deepcarskit._vendor.recbole.utils import EvaluatorType
from logging import getLogger


def create_dataset(config):
    """Load the local dataset appropriate for the configured model.

    Args:
        config (CARSConfig): Resolved settings for the current dataset, model and task.

    Returns:
        Dataset: Filtered interactions ready for splitting.

    Raises:
        ValueError: Dataset fields or contexts are invalid.
    """
    # David Wang: import the model dynamically
    dataset_module = importlib.import_module('deepcarskit.data.dataset')
    if hasattr(dataset_module, config['model'] + 'Dataset'):
        """ David Wang:
        if a data set is name after <model_name>Dataset in custom data set model, return the data set class object
        """
        return getattr(dataset_module, config['model'] + 'Dataset')(config)
    else:
        model_type = config['MODEL_TYPE']
        if model_type == ModelType.SEQUENTIAL:
            from .dataset import SequentialDataset
            return SequentialDataset(config)
        elif model_type == ModelType.KNOWLEDGE:
            from .dataset import KnowledgeBasedDataset
            return KnowledgeBasedDataset(config)
        elif model_type == ModelType.DECISIONTREE:
            from .dataset import DecisionTreeDataset
            return DecisionTreeDataset(config)
        else:
            from .dataset import Dataset
            return Dataset(config)


def save_split_dataloaders(config, dataloaders):
    """Cache a set of loaders in the configured checkpoint directory.

    Args:
        config (CARSConfig): Resolved settings for the current dataset, model and task.
        dataloaders (tuple): Split loaders produced for this configuration.

    Returns:
        None: Writes a local loader cache.
    """
    save_path = config['checkpoint_dir']
    os.makedirs(save_path, exist_ok=True)
    saved_dataloaders_file = f'{config["dataset"]}-for-{config["model"]}-dataloader.pth'
    file_path = os.path.join(save_path, saved_dataloaders_file)
    logger = getLogger()
    logger.info(set_color('Saved split dataloaders', 'blue') + f': {file_path}')
    save_cache(file_path, "loaders", dataloaders, config)


def load_split_dataloaders(saved_dataloaders_file, config=None):
    """Restore split loaders from a trusted file.

    Args:
        saved_dataloaders_file (str or Path): Trusted loader cache to read.
        config (CARSConfig or None): Settings for the cache identity check. Defaults to
            ``None``.

    Returns:
        tuple: Cached loaders after checking their identity.

    Raises:
        ValueError: Cache metadata is incompatible.
    """
    return load_cache(saved_dataloaders_file, "loaders", config)


def data_preparation(config, dataset, save=False, *, include_test=False):
    """Build FIT and VALID loaders and optionally include TEST.

    Ranking masks FIT history for VALID and adds VALID history for TEST.

    Args:
        config (CARSConfig): Resolved settings for the current dataset, model and task.
        dataset (Dataset): Dataset supplying the field schema and FIT vocabulary.
        save (bool): Compatibility flag. Use save_split_dataloaders to persist loaders.
            Defaults to ``False``.
        include_test (bool): Request TEST loaders when evaluate_test is enabled. Defaults
            to ``False``.

    Returns:
        tuple: Loaders for a holdout split or parallel lists of loaders for CV.

    Raises:
        ValueError: The configured partitions cannot be built.
    """
    from collections import defaultdict

    def prepare(parts):
        """Build loaders and independent history masks for a single split."""
        fit, valid, *held = parts
        train = get_dataloader(config, "train")(config, fit, None, shuffle=config["shuffle"])
        history = defaultdict(set)

        def add_history(data):
            """Add observed FIT-vocabulary items to each raw query's history."""
            for uc, item in zip(data.raw[data.ucid_field], data.inter_feat[data.iid_field].tolist()):
                if item > 1:
                    history[uc].add(item)

        def evaluation(data):
            """Construct a held-out loader with the current same-context mask."""
            args = dict(used_ids=history) if config["ranking"] else {}
            return get_dataloader(config, "evaluation")(config, data, None, shuffle=False, **args)

        add_history(fit)
        validation = evaluation(valid)
        if include_test and config["evaluate_test"]:
            add_history(valid)
            return train, validation, evaluation(held[0])
        return train, validation

    folds = dataset.build()
    if isinstance(folds, list):
        return prepare(folds)
    return tuple(map(list, zip(*(prepare(parts) for parts in folds.values()))))


def get_dataloader(config, phase):
    """Resolve the RecBole or context-aware loader for a stage.

    Args:
        config (CARSConfig): Resolved settings for the current dataset, model and task.
        phase (str): Use train for fitting or evaluation for held-out data.

    Returns:
        type: Loader class for the task and sampling strategy.
    """
    register_table = {
        "MultiDAE": _get_AE_dataloader,
        "MultiVAE": _get_AE_dataloader,
        'MacridVAE': _get_AE_dataloader,
        'CDAE': _get_AE_dataloader,
        'ENMF': _get_AE_dataloader,
        'RaCT': _get_AE_dataloader,
        'RecVAE': _get_AE_dataloader,
    }

    if config['model'] in register_table:
        return register_table[config['model']](config, phase)

    model_type = config['MODEL_TYPE']
    if phase == 'train':
        if config["negative_sampling"]["enabled"]:
            from .dataloader._sampled import _SampledLoader
            return _SampledLoader
        if model_type != ModelType.KNOWLEDGE:
            return TrainDataLoader
        else:
            return KnowledgeBasedDataLoader
    else:
        eval_strategy = config['eval_neg_sample_args']['strategy']
        if eval_strategy in {'none', 'by'}:
            if config['eval_type'] == EvaluatorType.RANKING:
                return LabledDataSortEvalDataLoader
            else:
                return NegSampleEvalDataLoader
        elif eval_strategy == 'full':
            return FullSortEvalDataLoader

def get_used_ids(config, dataset):
    """Collect observed items for each encoded user-context key.

    Args:
        config (CARSConfig): Resolved settings for the current dataset, model and task.
        dataset (Dataset): Dataset supplying the field schema and FIT vocabulary.

    Returns:
        numpy.ndarray: Sets of item IDs indexed by query ID.

    Raises:
        ValueError: Sampling is enabled and no unseen item is available.
    """
    used_item_id = None
    uc_num = dataset.user_context_num
    iid_field = dataset.iid_field
    ucid_field = dataset.ucid_field
    last = [set() for _ in range(uc_num)]
    cur = np.array([set(s) for s in last])
    for ucid, iid in zip(dataset.inter_feat[ucid_field].numpy(), dataset.inter_feat[iid_field].numpy()):
        cur[ucid].add(iid)
    last = used_item_id = cur

    if config["neg_sampling"] is None:
        return used_item_id
    for used_item_set in used_item_id:
        if len(used_item_set) + 1 == dataset.item_num:  # [pad] is a item.
            raise ValueError(
                'Some users have interacted with all items, '
                'which we can not sample negative items for them. '
                'Please set `user_inter_num_interval` to filter those users.'
            )
    return used_item_id

def _get_AE_dataloader(config, phase):
    """Customized function for VAE models to get correct dataloader class.

    Args:
        config (Config): An instance object of Config, used to record parameter information.
        phase (str): The stage of dataloader. It can only take two values: 'train' or 'evaluation'.

    Returns:
        type: The dataloader class that meets the requirements in :attr:`config` and :attr:`phase`.
    """
    if phase == 'train':
        return UserDataLoader
    else:
        eval_strategy = config['eval_neg_sample_args']['strategy']
        if eval_strategy in {'none', 'by'}:
            return NegSampleEvalDataLoader
        elif eval_strategy == 'full':
            return FullSortEvalDataLoader


def create_samplers(config, dataset, built_datasets):
    """Construct RecBole samplers for the two training stages.

    Args:
        config (CARSConfig): Resolved settings for the current dataset, model and task.
        dataset (Dataset): Dataset supplying the field schema and FIT vocabulary.
        built_datasets (list): Encoded partitions in train and validation order.

    Returns:
        tuple: Training and validation samplers, normally both None for labeled data.
    """
    phases = ['train', 'valid']
    train_neg_sample_args = config['train_neg_sample_args']
    eval_neg_sample_args = config['eval_neg_sample_args']

    sampler = None
    train_sampler, valid_sampler = None, None

    if train_neg_sample_args['strategy'] != 'none':
        if not config['repeatable']:
            sampler = Sampler(phases, built_datasets, train_neg_sample_args['distribution'])
        else:
            sampler = RepeatableSampler(phases, dataset, train_neg_sample_args['distribution'])
        train_sampler = sampler.set_phase('train')

    if eval_neg_sample_args['strategy'] != 'none':
        if sampler is None:
            if not config['repeatable']:
                sampler = Sampler(phases, built_datasets, eval_neg_sample_args['distribution'])
            else:
                sampler = RepeatableSampler(phases, dataset, eval_neg_sample_args['distribution'])
        else:
            sampler.set_distribution(eval_neg_sample_args['distribution'])
        valid_sampler = sampler.set_phase('valid')

    return train_sampler, valid_sampler

'''
def create_samplers(config, dataset, built_datasets):
    """Create sampler for training, validation and testing.

    Args:
        config (Config): An instance object of Config, used to record parameter information.
        dataset (Dataset): An instance object of Dataset, which contains all interaction records.
        built_datasets (list of Dataset): A list of split Dataset, which contains dataset for
            training, validation and testing.

    Returns:
        tuple:
            - train_sampler (AbstractSampler): The sampler for training.
            - valid_sampler (AbstractSampler): The sampler for validation.
            - test_sampler (AbstractSampler): The sampler for testing.
    """
    phases = ['train', 'valid', 'test']
    train_neg_sample_args = config['train_neg_sample_args']
    eval_neg_sample_args = config['eval_neg_sample_args']
    sampler = None
    train_sampler, valid_sampler, test_sampler = None, None, None

    if train_neg_sample_args['strategy'] != 'none':
        if not config['repeatable']:
            sampler = Sampler(phases, built_datasets, train_neg_sample_args['distribution'])
        else:
            sampler = RepeatableSampler(phases, dataset, train_neg_sample_args['distribution'])
        train_sampler = sampler.set_phase('train')

    if eval_neg_sample_args['strategy'] != 'none':
        if sampler is None:
            if not config['repeatable']:
                sampler = Sampler(phases, built_datasets, eval_neg_sample_args['distribution'])
            else:
                sampler = RepeatableSampler(phases, dataset, eval_neg_sample_args['distribution'])
        else:
            sampler.set_distribution(eval_neg_sample_args['distribution'])
        valid_sampler = sampler.set_phase('valid')
        test_sampler = sampler.set_phase('test')

    return train_sampler, valid_sampler, test_sampler
'''