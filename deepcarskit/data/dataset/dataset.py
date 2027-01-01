# @Time   : 2020/6/28
# @Author : Yupeng Hou
# @Email  : houyupeng@ruc.edu.cn

# UPDATE:
# @Time   : 2021/7/14 2021/7/1, 2020/11/10
# @Author : Yupeng Hou, Xingyu Pan, Yushuo Chen
# @Email  : houyupeng@ruc.edu.cn, xy_pan@foxmail.com, chenyushuo@ruc.edu.cn

# UPDATE:
# @Time   : 2021/12
# @Author : Yong Zheng
# @Notes  : made several changes to adapt it for CARS

"""Load local interaction files and manage context fields, IDs and feature matrices."""

import copy
from deepcarskit.utils.cache import save_cache
import os

import numpy
import pandas
from collections import Counter, defaultdict
from logging import getLogger

import numpy as np
import pandas as pd
import torch
import torch.nn.utils.rnn as rnn_utils
from scipy.sparse import coo_matrix

from deepcarskit._vendor.recbole.data.interaction import Interaction
from deepcarskit._vendor.recbole.utils import FeatureSource, FeatureType, get_local_time, set_color, EvaluatorType
from sklearn.model_selection import KFold, GroupKFold


class Dataset(object):
    """Store local features and raw context keys for fold-specific encoding.

    The interaction table starts as a DataFrame. Each fold has an encoded
    Interaction and a separate raw frame for grouping. The field2id_token and
    field2token_id maps translate between internal IDs and raw values. Field
    types, sources and maximum lengths live in field2type, field2source and
    field2seqlen. FIT determines the vocabulary shared by the held-out rows.
    """

    def __init__(self, config):
        """Load and check local interactions before building any fold.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.

        Raises:
            ValueError: Field definitions or composite context keys are inconsistent.
        """
        self.config = config
        self.dataset_name = config['dataset']
        self.logger = getLogger()
        self._from_scratch()  # David Wang: get data in here

    def _get_innerid_from_rawid(self, field, rawid):
        """Look up an external token in the field vocabulary."""
        innerid = -1
        dict = self.field2token_id[field]
        if(rawid in dict):
            innerid = dict[rawid]
        return innerid

    def _get_rawid_from_innerid(self, field, innerid):
        """Recover the original token for a field ID."""
        rawid = -1
        dict = self.field2token_id[field]
        if(innerid in dict.values()):
            rawid = list(dict.keys())[list(dict.values()).index(innerid)]
        return rawid

    def _get_uid_from_usercontexts(self, innerid_usercontexts):
        """Find the user associated with a user-context ID."""
        str_uc = self._get_rawid_from_innerid(self.config['USER_CONTEXT_FIELD'], innerid_usercontexts)
        list_strs = str_uc.split('_')
        uid = int(list_strs[0])
        return uid

    def _get_context_tuple_from_usercontexts(self, innerid_usercontexts):
        """Decode the context conditions for a user-context ID."""
        str_uc = self._get_rawid_from_innerid(self.config['USER_CONTEXT_FIELD'], innerid_usercontexts)
        list_strs = str_uc.split('_')
        list_integers = list(map(int, list_strs))
        del (list_integers[0])
        tuple_contexts = tuple(list_integers)
        return tuple_contexts

    def _get_context_fields(self):
        """Collect atomic context columns from the interaction schema."""
        label = self.config['LABEL_FIELD']
        rating = self.config['RATING_FIELD']
        cols = list(self.inter_feat.columns)
        cols.remove(self.uid_field)
        cols.remove(self.iid_field)
        cols.remove(self.ucid_field)
        if label in cols:
            cols.remove(label)
        if rating in cols:
            cols.remove(rating)
        return cols




    def _from_scratch(self):
        """Load dataset from scratch.
        Initialize attributes firstly, then load data from atomic files, pre-process the dataset lastly.
        """
        self.logger.debug(set_color(f'Loading {self.__class__} from scratch.', 'green'))

        self._get_preset()
        self._get_field_from_config()
        self._load_data(self.dataset_name, self.dataset_path)
        self._init_alias()
        self._data_processing()

    def _get_preset(self):
        """Initialization useful inside attributes.
        """
        self.dataset_path = self.config['data_path']

        self.field2type = {}
        self.field2source = {}
        self.field2id_token = {}
        self.field2token_id = {}
        self.field2seqlen = dict(self.config['seq_len'] or {})
        self.alias = {}
        self._preloaded_weight = {}
        self.benchmark_filename_list = self.config['benchmark_filename']

    def _get_field_from_config(self):
        """Initialization common field names.
        """
        self.uid_field = self.config['USER_ID_FIELD']
        self.iid_field = self.config['ITEM_ID_FIELD']
        self.ucid_field = self.config['USER_CONTEXT_FIELD']
        if self.config['eval_type'] == EvaluatorType.RANKING:
            self.label_field = self.config['LABEL_FIELD']
        else:
            self.label_field = self.config['RATING_FIELD']
        self.time_field = self.config['TIME_FIELD']

        if (self.uid_field is None) ^ (self.iid_field is None):
            raise ValueError(
                'USER_ID_FIELD and ITEM_ID_FIELD need to be set at the same time or not set at the same time.'
            )

        self.logger.debug(set_color('uid_field', 'blue') + f': {self.uid_field}')
        self.logger.debug(set_color('iid_field', 'blue') + f': {self.iid_field}')

    def _data_processing(self):
        """Data preprocessing, including:

        - Data filtering
        - Remap ID
        - Missing value imputation
        - Normalization
        - Preloading weights initialization
        """
        self.feat_name_list = self._build_feat_name_list()
        if self.benchmark_filename_list is None:
            self._data_filtering()

        # Keep raw fields until the fold's training partition is known.
        self.logger.info(f"Merged {self.merged_duplicates} duplicate (user, context, item) rows")

    def _data_filtering(self):
        """Data filtering

        - Filter missing user_id or item_id
        - Remove duplicated user-item interaction
        - Value-based data filtering
        - Remove interaction by user or item
        - K-core data filtering

        Note:
            After filtering, feats(``DataFrame``) has non-continuous index,
            thus :meth:`~deepcarskit.data.dataset.dataset.Dataset._reset_index` will reset the index of feats.
        """
        self._filter_nan_user_or_item()
        self._remove_duplication()
        self._filter_by_field_value()
        self._filter_inter_by_user_or_item()
        self._filter_by_inter_num()
        self._reset_index()

    def _build_feat_name_list(self):
        """Feat list building.

        Any feat loaded by Dataset can be found in ``feat_name_list``

        Returns:
            built feature name list.

        Note:
            Subclasses can inherit this method to add new feat.
        """
        feat_name_list = [
            feat_name for feat_name in ['inter_feat', 'user_feat', 'item_feat']
            if getattr(self, feat_name, None) is not None
        ]
        if self.config['additional_feat_suffix'] is not None:
            for suf in self.config['additional_feat_suffix']:
                if getattr(self, f'{suf}_feat', None) is not None:
                    feat_name_list.append(f'{suf}_feat')
        return feat_name_list

    def _load_data(self, token, dataset_path):
        """Load features.

        Firstly load interaction features, then user/item features optionally,
        finally load additional features if ``config['additional_feat_suffix']`` is set.

        Args:
            token (str): dataset name.
            dataset_path (str): path of dataset dir.
        """
        # David Wang: load interaction data, user data, item data
        expected = os.path.join(dataset_path, token + ".inter")
        if not os.path.isfile(expected):
            raise FileNotFoundError(f"Expected local interaction file: {os.path.abspath(expected)}")
        self._load_inter_feat(token, dataset_path)
        self.user_feat = self._load_user_or_item_feat(token, dataset_path, FeatureSource.USER, 'uid_field')
        self.item_feat = self._load_user_or_item_feat(token, dataset_path, FeatureSource.ITEM, 'iid_field')
        self._load_additional_feat(token, dataset_path)

    def _validate_contexts(self, frame):
        """Check that each composite situation and query key matches its components."""
        context = self.config["CONTEXT_SITUATION_FIELD"]
        reserved = {self.uid_field, self.iid_field, self.ucid_field, context,
                    self.config["RATING_FIELD"], self.config["LABEL_FIELD"]}
        dims = [k for k in frame if k not in reserved and self.field2type[k] == FeatureType.TOKEN]
        if not dims or context not in frame or self.ucid_field not in frame:
            raise ValueError(f"Expected context dimensions, {context} and {self.ucid_field}")
        self.context_dims = dims
        expected = frame[dims[0]].fillna("NA").astype(str)
        for col in dims[1:]:
            expected = expected + "_" + frame[col].fillna("NA").astype(str)
        uc = frame[self.uid_field].astype(str) + "_" + expected
        for key, values in ((context, expected), (self.ucid_field, uc)):
            bad = frame[key].fillna("NA") != values
            if bad.any():
                index = bad[bad].index[0]
                raise ValueError(f"Inconsistent {key} on row {index + 2}, expected {values[index]!r}")

    def _load_inter_feat(self, token, dataset_path):
        """Load interaction features.

        If ``config['benchmark_filename']`` is not set, load interaction features from ``.inter``.

        Otherwise, load interaction features from a file list, named ``dataset_name.xxx.inter``,
        where ``xxx`` if from ``config['benchmark_filename']``.
        After loading, ``self.file_size_list`` stores the length of each interaction file.

        Args:
            token (str): dataset name.
            dataset_path (str): path of dataset dir.
        """
        if self.benchmark_filename_list is None:
            inter_feat_path = os.path.join(dataset_path, f'{token}.inter')
            if not os.path.isfile(inter_feat_path):
                raise ValueError(f'File {inter_feat_path} not exist.')

            inter_feat = self._load_feat(inter_feat_path, FeatureSource.INTERACTION)
            self.logger.debug(f'Interaction feature loaded successfully from [{inter_feat_path}].')
            self._validate_contexts(inter_feat)
            self.inter_feat = inter_feat
        else:
            sub_inter_lens = []
            sub_inter_feats = []
            overall_field2seqlen = defaultdict(int)
            for filename in self.benchmark_filename_list:
                file_path = os.path.join(dataset_path, f'{token}.{filename}.inter')
                if os.path.isfile(file_path):
                    # David Wang: save data into a temporary data frame
                    temp = self._load_feat(file_path, FeatureSource.INTERACTION)
                    sub_inter_feats.append(temp)
                    sub_inter_lens.append(len(temp))
                    for field in self.field2seqlen:
                        overall_field2seqlen[field] = max(overall_field2seqlen[field], self.field2seqlen[field])
                else:
                    raise ValueError(f'File {file_path} not exist.')
            inter_feat = pd.concat(sub_inter_feats, ignore_index=True)
            # David Wang: save loaded data into inter_feat attribute
            self.inter_feat, self.file_size_list = inter_feat, sub_inter_lens
            self.field2seqlen = overall_field2seqlen

    def _load_user_or_item_feat(self, token, dataset_path, source, field_name):
        """Load user/item features.

        Args:
            token (str): dataset name.
            dataset_path (str): path of dataset dir.
            source (FeatureSource): source of user/item feature.
            field_name (str): ``uid_field`` or ``iid_field``

        Returns:
            pandas.DataFrame: Loaded feature

        Note:
            ``user_id`` and ``item_id`` has source :obj:`~deepcarskit.utils.enum_type.FeatureSource.USER_ID` and
            :obj:`~deepcarskit.utils.enum_type.FeatureSource.ITEM_ID`
        """
        feat_path = os.path.join(dataset_path, f'{token}.{source.value}')
        if os.path.isfile(feat_path):
            feat = self._load_feat(feat_path, source)
            self.logger.debug(f'[{source.value}] feature loaded successfully from [{feat_path}].')
        else:
            feat = None
            self.logger.debug(f'[{feat_path}] not found, [{source.value}] features are not loaded.')

        field = getattr(self, field_name, None)
        if feat is not None and field is None:
            raise ValueError(f'{field_name} must be exist if {source.value}_feat exist.')
        if feat is not None and field not in feat:
            raise ValueError(f'{field_name} must be loaded if {source.value}_feat is loaded.')

        if field in self.field2source:
            self.field2source[field] = FeatureSource(source.value + '_id')
        return feat

    def _load_additional_feat(self, token, dataset_path):
        """Read one local feature table for each configured additional suffix.

        Args:
            token (str): Dataset name used as the file stem.
            dataset_path (str): Directory containing the data files.

        Raises:
            ValueError: The target attribute exists or the requested file is missing.
        """
        if self.config['additional_feat_suffix'] is None:
            return
        for suf in self.config['additional_feat_suffix']:
            if hasattr(self, f'{suf}_feat'):
                raise ValueError(f'{suf}_feat already exist.')
            feat_path = os.path.join(dataset_path, f'{token}.{suf}')
            if os.path.isfile(feat_path):
                feat = self._load_feat(feat_path, suf)
            else:
                raise ValueError(f'Additional feature file [{feat_path}] not found.')
            setattr(self, f'{suf}_feat', feat)

    def _get_load_and_unload_col(self, source):
        """Resolve inclusion and exclusion lists for one feature source.

        Args:
            source (FeatureSource or str): Interaction, user, item or auxiliary table.

        Returns:
            tuple: The applicable ``load_col`` and ``unload_col`` selections.
        """
        if isinstance(source, FeatureSource):
            source = source.value
        if self.config['load_col'] is None:
            load_col = None
        elif source not in self.config['load_col']:
            load_col = set()
        elif self.config['load_col'][source] == '*':
            load_col = None
        else:
            load_col = set(self.config['load_col'][source])

        if self.config['unload_col'] is not None and source in self.config['unload_col']:
            unload_col = set(self.config['unload_col'][source])
        else:
            unload_col = None


        self.logger.debug(set_color(f'[{source}]: ', 'pink'))
        self.logger.debug(set_color('\t load_col', 'blue') + f': [{load_col}]')
        self.logger.debug(set_color('\t unload_col', 'blue') + f': [{unload_col}]')


        return load_col, unload_col

    def _load_feat(self, filepath, source):
        """Load features according to source into :class:`pandas.DataFrame`.

        Set features' properties, e.g. type, source and length.

        Args:
            filepath (str): path of input file.
            source (FeatureSource or str): source of input file.

        Returns:
            pandas.DataFrame: Loaded feature

        Note:
            For sequence features, ``seqlen`` will be loaded, but data in DataFrame will not be cut off.
            Their length is limited only after calling :meth:`~_dict_to_interaction` or
            :meth:`~_dataframe_to_interaction`
        """
        self.logger.debug(set_color(f'Loading feature from [{filepath}] (source: [{source}]).', 'green'))


        load_col, unload_col = self._get_load_and_unload_col(source)
        if load_col == set():
            return None


        # David Wang: identify columns and data type
        field_separator = self.config['field_separator']
        columns = []
        usecols = []
        dtype = {}
        encoding = self.config['encoding']
        with open(filepath, 'r', encoding=encoding) as f:
            head = f.readline()[:-1]
        for field_type in head.split(field_separator):
            field, ftype = field_type.split(':')
            try:
                ftype = FeatureType(ftype)
            except ValueError:
                raise ValueError(f'Type {ftype} from field {field} is not supported.')


            if load_col is not None and field not in load_col:
               continue
            if unload_col is not None and field in unload_col:
                continue

            if isinstance(source, FeatureSource) or source != 'link':
                self.field2source[field] = source
                self.field2type[field] = ftype
                if not ftype.value.endswith('seq'):
                    self.field2seqlen[field] = 1
            columns.append(field)   # David Wang: ['user_id', 'item_id', 'rating', 'timestamp']
            usecols.append(field_type)   # David Wang:  ['user_id:token', 'item_id:token', 'rating:float', 'timestamp:float']
            dtype[field_type] = np.float64 if ftype == FeatureType.FLOAT else object

        if len(columns) == 0:
            self.logger.warning(f'No columns has been loaded from [{source}]')
            return None

        # David Wang: load data into data frame
        df = pd.read_csv(
            filepath, delimiter=self.config['field_separator'], usecols=usecols, dtype=dtype, encoding=encoding,
            keep_default_na=False, na_values=[""]
        )

        df.columns = columns

        # David Wang: clear up data with NA or None value
        seq_separator = self.config['seq_separator']
        for field in columns:
            ftype = self.field2type[field]
            if not ftype.value.endswith('seq'):
                continue
            df[field] = df[field].fillna('')
            if ftype == FeatureType.TOKEN_SEQ:
                df[field] = [np.array(list(filter(None, _.split(seq_separator)))) for _ in df[field].values]
            elif ftype == FeatureType.FLOAT_SEQ:
                df[field] = [np.array(list(map(float, filter(None, _.split(seq_separator))))) for _ in df[field].values]
            if field in self.field2seqlen:
                limit = self.field2seqlen[field]
                df[field] = [row[:limit] for row in df[field].values]
            else:
                self.field2seqlen[field] = max(map(len, df[field].values))

        return df

    def _set_alias(self, alias_name, default_value):
        """Register fields that share a token space with a primary ID."""
        alias = self.config[f'alias_of_{alias_name}'] or []
        alias = np.array(list(filter(None, default_value)) + alias)
        _, idx = np.unique(alias, return_index=True)
        self.alias[alias_name] = alias[np.sort(idx)]

    def _init_alias(self):
        """Set :attr:`alias_of_user_id` and :attr:`alias_of_item_id`. And set :attr:`_rest_fields`.
        """
        self._set_alias('user_id', [self.uid_field])
        self._set_alias('item_id', [self.iid_field])

        for alias_name_1, alias_1 in self.alias.items():
            for alias_name_2, alias_2 in self.alias.items():
                if alias_name_1 != alias_name_2:
                    intersect = np.intersect1d(alias_1, alias_2, assume_unique=True)
                    if len(intersect) > 0:
                        raise ValueError(
                            f'`alias_of_{alias_name_1}` and `alias_of_{alias_name_2}` '
                            f'should not have the same field {list(intersect)}.'
                        )

        self._rest_fields = self.token_like_fields
        for alias_name, alias in self.alias.items():
            isin = np.isin(alias, self._rest_fields, assume_unique=True)
            if isin.all() is False:
                raise ValueError(
                    f'`alias_of_{alias_name}` should not contain '
                    f'non-token-like field {list(alias[~isin])}.'
                )
            self._rest_fields = np.setdiff1d(self._rest_fields, alias, assume_unique=True)

    def _user_item_feat_preparation(self):
        """Sort :attr:`user_feat` and :attr:`item_feat` by ``user_id`` or ``item_id``.
        Missing values will be filled later.
        """
        if self.user_feat is not None:
            new_user_df = pd.DataFrame({self.uid_field: np.arange(self.user_num)})
            self.user_feat = pd.merge(new_user_df, self.user_feat, on=self.uid_field, how='left')
            self.logger.debug(set_color('ordering user features by user id.', 'green'))
        if self.item_feat is not None:
            new_item_df = pd.DataFrame({self.iid_field: np.arange(self.item_num)})
            self.item_feat = pd.merge(new_item_df, self.item_feat, on=self.iid_field, how='left')
            self.logger.debug(set_color('ordering item features by item id.', 'green'))

    def _preload_weight_matrix(self):
        """Convert configured weights to arrays indexed by token ID."""
        preload_fields = self.config['preload_weight']
        if preload_fields is None:
            return

        self.logger.debug(f'Preload weight matrix for {preload_fields}.')

        for preload_id_field, preload_value_field in preload_fields.items():
            if preload_id_field not in self.field2source:
                raise ValueError(f'Preload id field [{preload_id_field}] not exist.')
            if preload_value_field not in self.field2source:
                raise ValueError(f'Preload value field [{preload_value_field}] not exist.')
            pid_source = self.field2source[preload_id_field]
            pv_source = self.field2source[preload_value_field]
            if pid_source != pv_source:
                raise ValueError(
                    f'Preload id field [{preload_id_field}] is from source [{pid_source}],'
                    f'while preload value field [{preload_value_field}] is from source [{pv_source}], '
                    f'which should be the same.'
                )

            id_ftype = self.field2type[preload_id_field]
            value_ftype = self.field2type[preload_value_field]
            if id_ftype != FeatureType.TOKEN:
                raise ValueError(f'Preload id field [{preload_id_field}] should be type token, but is [{id_ftype}].')
            if value_ftype not in {FeatureType.FLOAT, FeatureType.FLOAT_SEQ}:
                self.logger.warning(
                    f'Field [{preload_value_field}] with type [{value_ftype}] is not `float` or `float_seq`, '
                    f'which will not be handled by preload matrix.'
                )
                continue

            token_num = self.num(preload_id_field)
            feat = self.field2feats(preload_id_field)[0]
            if value_ftype == FeatureType.FLOAT:
                matrix = np.zeros(token_num)
                matrix[feat[preload_id_field]] = feat[preload_value_field]
            else:
                max_len = self.field2seqlen[preload_value_field]
                matrix = np.zeros((token_num, max_len))
                preload_ids = feat[preload_id_field].values
                preload_values = feat[preload_value_field].to_list()
                for pid, prow in zip(preload_ids, preload_values):
                    length = len(prow)
                    if length <= max_len:
                        matrix[pid, :length] = prow
                    else:
                        matrix[pid] = prow[:max_len]
            self._preloaded_weight[preload_id_field] = matrix

    def _fill_nan(self):
        """Missing value imputation.

        For fields with type :obj:`~deepcarskit.utils.enum_type.FeatureType.TOKEN`, missing value will be filled by
        ``[PAD]``, which indexed as 0.

        For fields with type :obj:`~deepcarskit.utils.enum_type.FeatureType.FLOAT`, missing value will be filled by
        the average of original data.
        """
        self.logger.debug(set_color('Filling nan', 'green'))

        for feat_name in self.feat_name_list:
            feat = getattr(self, feat_name)
            for field in feat:
                ftype = self.field2type[field]
                if ftype == FeatureType.TOKEN:
                    column = feat[field]
                    # Raw text IDs and the integer padding token must coexist.
                    if not pd.api.types.is_numeric_dtype(column):
                        column = column.astype(object)
                    feat[field] = column.where(column.notna(), 0)
                elif ftype == FeatureType.FLOAT:
                    column = feat[field].astype(np.float64)
                    feat[field] = column.fillna(column.mean())
                else:
                    dtype = np.int64 if ftype == FeatureType.TOKEN_SEQ else float
                    feat[field] = [np.empty(0, dtype=dtype) if pd.api.types.is_scalar(x) and pd.isna(x)
                                   else x for x in feat[field]]

    def _normalize(self):
        """Apply min-max scaling to the selected floating-point fields.

        Raises:
            ValueError: Both ``normalize_field`` and ``normalize_all`` were requested.
        """
        if self.config['normalize_field'] is not None and self.config['normalize_all'] is True:
            raise ValueError('Normalize_field and normalize_all can\'t be set at the same time.')

        if self.config['normalize_field']:
            fields = self.config['normalize_field']
            for field in fields:
                if field not in self.field2type:
                    raise ValueError(f'Field [{field}] does not exist.')
                ftype = self.field2type[field]
                if ftype != FeatureType.FLOAT and ftype != FeatureType.FLOAT_SEQ:
                    self.logger.warning(f'{field} is not a FLOAT/FLOAT_SEQ feat, which will not be normalized.')
        elif self.config['normalize_all']:
            fields = self.float_like_fields
        else:
            return

        self.logger.debug(set_color('Normalized fields', 'blue') + f': {fields}')

        for field in fields:
            for feat in self.field2feats(field):

                def norm(arr):
                    arr = np.asarray(arr, dtype=np.float64)
                    mx, mn = max(arr), min(arr)
                    if mx == mn:
                        self.logger.warning(f'All the same value in [{field}] from [{feat}_feat].')
                        arr = 1.0
                    else:
                        arr = (arr - mn) / (mx - mn)
                    return arr

                ftype = self.field2type[field]
                if ftype == FeatureType.FLOAT:
                    feat[field] = norm(feat[field].values)
                elif ftype == FeatureType.FLOAT_SEQ:
                    split_point = np.cumsum(feat[field].map(len).to_numpy(dtype=np.int64))[:-1]
                    feat[field] = np.split(norm(np.concatenate(feat[field].tolist())), split_point)

    def _filter_nan_user_or_item(self):
        """Filter NaN user_id and item_id
        """
        for field, name in zip([self.uid_field, self.iid_field], ['user', 'item']):
            feat = getattr(self, name + '_feat')
            if feat is not None:
                dropped_feat = feat.index[feat[field].isnull()]
                if len(dropped_feat):
                    self.logger.warning(
                        f'In {name}_feat, line {list(dropped_feat + 2)}, {field} do not exist, so they will be removed.'
                    )
                    setattr(self, name + '_feat', feat.drop(dropped_feat))
            if field is not None:
                dropped_inter = self.inter_feat.index[self.inter_feat[field].isnull()]
                if len(dropped_inter):
                    self.logger.warning(
                        f'In inter_feat, line {list(dropped_inter + 2)}, {field} do not exist, so they will be removed.'
                    )
                    self.inter_feat = self.inter_feat.drop(dropped_inter)

    def _remove_duplication(self):
        """Average ratings for identical user, situation and item keys before splitting."""
        keys = [self.uid_field, self.ucid_field, self.iid_field]
        rating = self.config["RATING_FIELD"]
        frame = self.inter_feat
        keep = self.config["rm_dup_inter"] or "first"
        if self.time_field in frame and self.config["rm_dup_inter"]:
            frame = frame.sort_values(self.time_field, kind="stable")
        before = len(frame)
        frame[rating] = frame.groupby(keys, sort=False, observed=False, group_keys=True, dropna=True)[rating].transform("mean")
        self.inter_feat = frame.drop_duplicates(subset=keys, keep=keep)
        self.merged_duplicates = before - len(self.inter_feat)

    def _filter_by_inter_num(self):
        """Filter users and items until all counts meet their configured intervals.

        Removing an item can change a user's count and vice versa, so repeat the
        filter until the remaining rows satisfy both constraints.
        """
        if self.uid_field is None or self.iid_field is None:
            return

        user_inter_num_interval = self._parse_intervals_str(self.config['user_inter_num_interval'])
        item_inter_num_interval = self._parse_intervals_str(self.config['item_inter_num_interval'])

        user_inter_num = Counter(self.inter_feat[self.uid_field].values) if user_inter_num_interval else Counter()
        item_inter_num = Counter(self.inter_feat[self.iid_field].values) if item_inter_num_interval else Counter()

        while True:
            ban_users = self._get_illegal_ids_by_inter_num(
                field=self.uid_field,
                feat=self.user_feat,
                inter_num=user_inter_num,
                inter_interval=user_inter_num_interval
            )
            ban_items = self._get_illegal_ids_by_inter_num(
                field=self.iid_field,
                feat=self.item_feat,
                inter_num=item_inter_num,
                inter_interval=item_inter_num_interval
            )

            if len(ban_users) == 0 and len(ban_items) == 0:
                break

            if self.user_feat is not None:
                dropped_user = self.user_feat[self.uid_field].isin(ban_users)
                self.user_feat = self.user_feat.drop(self.user_feat.index[dropped_user])

            if self.item_feat is not None:
                dropped_item = self.item_feat[self.iid_field].isin(ban_items)
                self.item_feat = self.item_feat.drop(self.item_feat.index[dropped_item])

            dropped_inter = pd.Series(False, index=self.inter_feat.index)
            user_inter = self.inter_feat[self.uid_field]
            item_inter = self.inter_feat[self.iid_field]
            dropped_inter |= user_inter.isin(ban_users)
            dropped_inter |= item_inter.isin(ban_items)

            user_inter_num -= Counter(user_inter[dropped_inter].values)
            item_inter_num -= Counter(item_inter[dropped_inter].values)

            dropped_index = self.inter_feat.index[dropped_inter]
            self.logger.debug(f'[{len(dropped_index)}] dropped interactions.')
            self.inter_feat = self.inter_feat.drop(dropped_index)

    def _get_illegal_ids_by_inter_num(self, field, feat, inter_num, inter_interval=None):
        """Identify IDs whose interaction counts fall outside the allowed intervals.

        Args:
            field (str): User or item identifier column.
            feat (pandas.DataFrame): Feature rows for the selected IDs.
            inter_num (Counter): Interaction count by ID.
            inter_interval (list, optional): Allowed count intervals. Defaults to None.

        Returns:
            set: IDs excluded by the count constraints.
        """
        self.logger.debug(
            set_color('get_illegal_ids_by_inter_num', 'blue') + f': field=[{field}], inter_interval=[{inter_interval}]'
        )

        if inter_interval is not None:
            if len(inter_interval) > 1:
                self.logger.warning(f'More than one interval of interaction number are given!')

        ids = {id_ for id_ in inter_num if not self._within_intervals(inter_num[id_], inter_interval)}

        if feat is not None:
            min_num = inter_interval[0][1] if inter_interval else -1
            for id_ in feat[field].values:
                if inter_num[id_] < min_num:
                    ids.add(id_)
        self.logger.debug(f'[{len(ids)}] illegal_ids_by_inter_num, field=[{field}]')
        return ids

    def _parse_intervals_str(self, intervals_str):
        """Given string of intervals, return the list of endpoints tuple, where a tuple corresponds to an interval.

        Args:
            intervals_str (str): the string of intervals, such as "(0,1];[3,4)".

        Returns:
            list of endpoint tuple, such as [('(', 0, 1.0 , ']'), ('[', 3.0, 4.0 , ')')].
        """
        if intervals_str is None:
            return None

        endpoints = []
        for endpoint_pair_str in str(intervals_str).split(';'):
            endpoint_pair_str = endpoint_pair_str.strip()
            left_bracket, right_bracket = endpoint_pair_str[0], endpoint_pair_str[-1]
            endpoint_pair = endpoint_pair_str[1:-1].split(',')
            if not (len(endpoint_pair) == 2 and left_bracket in ['(', '['] and right_bracket in [')', ']']):
                self.logger.warning(f'{endpoint_pair_str} is an illegal interval!')
                continue

            left_point, right_point = float(endpoint_pair[0]), float(endpoint_pair[1])
            if left_point > right_point:
                self.logger.warning(f'{endpoint_pair_str} is an illegal interval!')

            endpoints.append((left_bracket, left_point, right_point, right_bracket))
        return endpoints

    def _within_intervals(self, num, intervals):
        """ return Ture if the num is in the intervals.

        Note:
            return true when the intervals is None.
        """
        result = True
        for i, (left_bracket, left_point, right_point, right_bracket) in enumerate(intervals):
            temp_result = num >= left_point if left_bracket == '[' else num > left_point
            temp_result &= num <= right_point if right_bracket == ']' else num < right_point
            result = temp_result if i == 0 else result | temp_result
        return result

    def _filter_by_field_value(self):
        """Filter features according to its values.
        """

        val_intervals = [] if self.config['val_interval'] is None else self.config['val_interval']
        self.logger.debug(set_color('drop_by_value', 'blue') + f': val={val_intervals}')

        for field in val_intervals:
            if field not in self.field2type:
                raise ValueError(f'Field [{field}] not defined in dataset.')
            if self.field2type[field] not in {FeatureType.FLOAT, FeatureType.FLOAT_SEQ}:
                raise ValueError(f'Field [{field}] is not float-like field in dataset, which can\'t be filter.')

            field_val_interval = self._parse_intervals_str(val_intervals[field])
            for feat in self.field2feats(field):
                name = next(n for n in self.feat_name_list if getattr(self, n) is feat)
                keep = self._within_intervals(feat[field].values, field_val_interval)
                setattr(self, name, feat.drop(feat.index[~keep]))

    def _reset_index(self):
        """Reset index for all feats in :attr:`feat_name_list`.
        """
        for feat_name in self.feat_name_list:
            feat = getattr(self, feat_name)
            if feat.empty:
                raise ValueError('Some feat is empty, please check the filtering settings.')
            setattr(self, feat_name, feat.reset_index(drop=True))

    def _del_col(self, feat, field):
        """Delete columns

        Args:
            feat (pandas.DataFrame or Interaction): the feat contains field.
            field (str): field name to be dropped.
        """
        self.logger.debug(f'Delete column [{field}].')
        if isinstance(feat, Interaction):
            feat.drop(column=field)
        else:
            del feat[field]
        for dct in [self.field2id_token, self.field2token_id, self.field2seqlen, self.field2source, self.field2type]:
            if field in dct:
                del dct[field]

    def _filter_inter_by_user_or_item(self):
        """Remove interaction in inter_feat which user or item is not in user_feat or item_feat.
        """
        if self.config['filter_inter_by_user_or_item'] is not True:
            return

        remained_inter = pd.Series(True, index=self.inter_feat.index)

        if self.user_feat is not None:
            remained_uids = self.user_feat[self.uid_field].values
            remained_inter &= self.inter_feat[self.uid_field].isin(remained_uids)

        if self.item_feat is not None:
            remained_iids = self.item_feat[self.iid_field].values
            remained_inter &= self.inter_feat[self.iid_field].isin(remained_iids)

        self.inter_feat = self.inter_feat.drop(self.inter_feat.index[~remained_inter])

    def _get_remap_list(self, field_list):
        """Transfer set of fields in the same remapping space into remap list.

        If ``uid_field`` or ``iid_field`` in ``field_set``,
        field in :attr:`inter_feat` will be remapped firstly,
        then field in :attr:`user_feat` or :attr:`item_feat` will be remapped next, finally others.

        Args:
            field_list (numpy.ndarray): List of fields in the same remapping space.

        Returns:
            list:
            - feat (pandas.DataFrame)
            - field (str)
            - ftype (FeatureType)

            They will be concatenated in order, and remapped together.
        """

        remap_list = []
        for field in field_list:
            ftype = self.field2type[field]
            for feat in self.field2feats(field):
                if field == self.ucid_field:
                    # update the values in the filed of context sitution
                    # raw value: nominal text values
                    # new value: mapped innerID
                    context_cols = []
                    context_cols.append(self.uid_field)
                    context_cols += list(feat.columns[3:])
                    context_cols.remove(self.ucid_field)
                    if self.config['LABEL_FIELD'] in context_cols:
                        context_cols.remove(self.config['LABEL_FIELD'])
                    # use new inner ID to replace the raw context conditions
                    feat[self.ucid_field] = feat[context_cols[0]].astype(str)
                    for i in range(1, len(context_cols)):
                        feat[self.ucid_field] = feat[self.ucid_field].str.cat(feat[context_cols[i]].astype(str), sep='_')

                remap_list.append((feat, field, ftype))
        return remap_list

    def _remap_ID_all(self):
        """Remap all token-like fields.
        """
        for alias in self.alias.values():
            remap_list = self._get_remap_list(alias)
            self._remap(remap_list)

        for field in self._rest_fields:
            remap_list = self._get_remap_list(np.array([field]))
            self._remap(remap_list)

    def _concat_remaped_tokens(self, remap_list):
        """Given ``remap_list``, concatenate values in order.

        Args:
            remap_list (list): See :meth:`_get_remap_list` for detail.

        Returns:
            tuple: tuple of:
            - tokens after concatenation.
            - split points that can be used to restore the concatenated tokens.
        """
        tokens = []
        for feat, field, ftype in remap_list:
            if ftype == FeatureType.TOKEN:
                tokens.append(feat[field].values)
            elif ftype == FeatureType.TOKEN_SEQ:
                tokens.append(np.concatenate(feat[field].tolist()))
        split_point = np.cumsum(list(map(len, tokens)))[:-1]
        tokens = np.concatenate(tokens)
        return tokens, split_point



    def _remap(self, remap_list):
        """Remap tokens using :meth:`pandas.factorize`.

        Args:
            remap_list (list): See :meth:`_get_remap_list` for detail.
        """
        if len(remap_list) == 0:
            return

        # get data frame
        data_tuple = remap_list[0]
        df = data_tuple[0]

        # start remapping
        tokens, split_point = self._concat_remaped_tokens(remap_list)
        new_ids_list, mp = pd.factorize(tokens)
        new_ids_list = np.split(new_ids_list + 1, split_point)
        mp = np.array(['[PAD]'] + list(mp))
        token_id = {t: i for i, t in enumerate(mp)}

        for (feat, field, ftype), new_ids in zip(remap_list, new_ids_list):
            if field not in self.field2id_token:
                self.field2id_token[field] = mp
                self.field2token_id[field] = token_id
            if ftype == FeatureType.TOKEN:
                feat[field] = new_ids
            elif ftype == FeatureType.TOKEN_SEQ:
                split_point = np.cumsum(feat[field].map(len).to_numpy(dtype=np.int64))[:-1]
                feat[field] = np.split(new_ids, split_point)

    def _change_feat_format(self):
        """Change feat format from :class:`pandas.DataFrame` to :class:`Interaction`.
        """
        for feat_name in self.feat_name_list:
            feat = getattr(self, feat_name)
            setattr(self, feat_name, self._dataframe_to_interaction(feat))

    def unique(self, field):
        """List distinct tokens in the fitted vocabulary.

        Args:
            field (str): Registered feature name.

        Returns:
            numpy.ndarray: Sorted external values including reserved entries.
        """
        values = numpy.unique(self.field2id_token[field])
        return values

    def num(self, field):
        """Find the size of a field for allocating model inputs.

        Args:
            field (str): Registered feature name.

        Returns:
            int: Vocabulary size for tokens or maximum width for numeric fields.

        Raises:
            ValueError: The field is unknown.
        """
        if field not in self.field2type:
            raise ValueError(f'Field [{field}] not defined in dataset.')
        if self.field2type[field] not in {FeatureType.TOKEN, FeatureType.TOKEN_SEQ}:
            return self.field2seqlen[field]
        else:
            return len(self.field2id_token[field])

    def fields(self, ftype=None, source=None):
        """List fields matching both type and source filters.

        Args:
            ftype (iterable or None): Accepted FeatureType members, or all types if
                omitted. Defaults to ``None``.
            source (iterable or None): Accepted FeatureSource members, or all standard
                sources. Defaults to ``None``.

        Returns:
            list: Matching field names in registration order.
        """
        ftype = set(ftype) if ftype is not None else set(FeatureType)
        source = set(source) if source is not None else set(FeatureSource)
        ret = []
        for field in self.field2type:
            tp = self.field2type[field]
            src = self.field2source[field]
            if tp in ftype and src in source:
                ret.append(field)
        return ret

    @property
    def float_like_fields(self):
        """Select continuous features.

        Returns:
            list: Scalar and sequence float field names.
        """
        return self.fields(ftype=[FeatureType.FLOAT, FeatureType.FLOAT_SEQ])

    @property
    def token_like_fields(self):
        """Select categorical features.

        Returns:
            list: Scalar and sequence token field names.
        """
        return self.fields(ftype=[FeatureType.TOKEN, FeatureType.TOKEN_SEQ])

    @property
    def seq_fields(self):
        """Select variable-length features.

        Returns:
            list: Names of float and token sequence fields.
        """
        return self.fields(ftype=[FeatureType.FLOAT_SEQ, FeatureType.TOKEN_SEQ])

    @property
    def non_seq_fields(self):
        """Select scalar features.

        Returns:
            list: Names of individual float and token fields.
        """
        return self.fields(ftype=[FeatureType.FLOAT, FeatureType.TOKEN])

    def set_field_property(self, field, field_type, field_source, field_seqlen):
        """Register a feature type, source and maximum width.

        Args:
            field (str): Registered feature name.
            field_type (FeatureType): Token, float or the corresponding sequence type.
            field_source (FeatureSource): Interaction, user, item or other feature
                source.
            field_seqlen (int): Positive maximum length, one for a scalar.

        Returns:
            None: Updates the schema dictionaries.
        """
        self.field2type[field] = field_type
        self.field2source[field] = field_source
        self.field2seqlen[field] = field_seqlen

    def copy_field_property(self, dest_field, source_field):
        """Copy metadata from the source to the destination field.

        Args:
            dest_field (str): Name to receive the source metadata.
            source_field (str): Name with existing field metadata.

        Returns:
            None: Updates the destination schema.
        """
        self.field2type[dest_field] = self.field2type[source_field]
        self.field2source[dest_field] = self.field2source[source_field]
        self.field2seqlen[dest_field] = self.field2seqlen[source_field]

    def field2feats(self, field):
        """Locate the tables containing a field.

        Args:
            field (str): Registered feature name.

        Returns:
            list: Interaction and any matching side feature tables.

        Raises:
            ValueError: The field has no registered source.
        """
        if field not in self.field2source:
            raise ValueError(f'Field [{field}] not defined in dataset.')
        if field == self.uid_field:
            feats = [self.inter_feat]
            if self.user_feat is not None:
                feats.append(self.user_feat)
        elif field == self.iid_field:
            feats = [self.inter_feat]
            if self.item_feat is not None:
                feats.append(self.item_feat)
        else:
            source = self.field2source[field]
            if not isinstance(source, str):
                source = source.value
            feats = [getattr(self, f'{source}_feat')]
        return feats

    def token2id(self, field, tokens):
        """Encode known tokens with the fitted mapping.

        Args:
            field (str): Registered feature name.
            tokens (str or sequence): Known external tokens for this field.

        Returns:
            int or numpy.ndarray: IDs in input order.

        Raises:
            ValueError: A token is unknown.
            TypeError: The token container is unsupported.
        """
        if isinstance(tokens, str):
            if tokens in self.field2token_id[field]:
                return self.field2token_id[field][tokens]
            else:
                raise ValueError(f'token [{tokens}] is not existed in {field}')
        elif isinstance(tokens, (list, np.ndarray)):
            return np.array([self.token2id(field, token) for token in tokens])
        else:
            raise TypeError(f'The type of tokens [{tokens}] is not supported')

    def id2token(self, field, ids):
        """Decode internal identifiers.

        Args:
            field (str): Registered feature name.
            ids (int or array-like): In-range internal IDs for this field.

        Returns:
            str or numpy.ndarray: Original tokens in input order.

        Raises:
            ValueError: The lookup fails or the index shape is unsupported.
        """
        try:
            return self.field2id_token[field][ids]
        except IndexError:
            if isinstance(ids, list):
                raise ValueError(f'[{ids}] is not a one-dimensional list.')
            else:
                raise ValueError(f'[{ids}] is not a valid ids.')

    def counter(self, field):
        """Count occurrences of a scalar interaction token.

        Args:
            field (str): Registered feature name.

        Returns:
            Counter: Frequency by token ID.

        Raises:
            ValueError: The field is missing or has a non-token type.
        """
        if field not in self.inter_feat:
            raise ValueError(f'Field [{field}] is not defined in ``inter_feat``.')
        if self.field2type[field] == FeatureType.TOKEN:
            if isinstance(self.inter_feat, pd.DataFrame):
                return Counter(self.inter_feat[field].values)
            else:
                return Counter(self.inter_feat[field].numpy())
        else:
            raise ValueError(f'Field [{field}] is not a token field.')

    @property
    def user_counter(self):
        """Count interactions per user.

        Returns:
            Counter: Row counts by user ID.
        """
        self._check_field('uid_field')
        return self.counter(self.uid_field)

    @property
    def item_counter(self):
        """Count interactions per item.

        Returns:
            Counter: Row counts by item ID.
        """
        self._check_field('iid_field')
        return self.counter(self.iid_field)

    @property
    def user_num(self):
        """Size the user embedding table.

        Returns:
            int: Number of user IDs including reserved IDs.
        """
        self._check_field('uid_field')
        return self.num(self.uid_field)

    @property
    def item_num(self):
        """Size the item embedding table.

        Returns:
            int: Number of item IDs including reserved IDs.
        """
        self._check_field('iid_field')
        return self.num(self.iid_field)

    @property
    def user_context_num(self):
        """Count entries in the user-context vocabulary.

        Returns:
            int: Vocabulary size including reserved entries.
        """
        self._check_field('ucid_field')
        return self.num(self.ucid_field)

    @property
    def inter_num(self):
        """Count interaction records.

        Returns:
            int: Number of rows in this partition.
        """
        return len(self.inter_feat)

    @property
    def avg_actions_of_users(self):
        """Average interaction counts across observed users.

        Returns:
            float: Mean records per user.
        """
        if isinstance(self.inter_feat, pd.DataFrame):
            return np.mean(self.inter_feat.groupby(self.uid_field, sort=True, observed=False, group_keys=True, dropna=True).size())
        else:
            return np.mean(list(Counter(self.inter_feat[self.uid_field].numpy()).values()))

    @property
    def avg_actions_of_items(self):
        """Average interaction counts across observed items.

        Returns:
            float: Mean records per item.
        """
        if isinstance(self.inter_feat, pd.DataFrame):
            return np.mean(self.inter_feat.groupby(self.iid_field, sort=True, observed=False, group_keys=True, dropna=True).size())
        else:
            return np.mean(list(Counter(self.inter_feat[self.iid_field].numpy()).values()))

    @property
    def avg_actions_of_user_context(self):
        """Average interaction counts across observed user-context keys.

        Returns:
            float: Mean records per query key.
        """
        if isinstance(self.inter_feat, pd.DataFrame):
            return np.mean(self.inter_feat.groupby(self.ucid_field, sort=True, observed=False, group_keys=True, dropna=True).size())
        else:
            return np.mean(list(Counter(self.inter_feat[self.ucid_field].numpy()).values()))

    @property
    def sparsity(self):
        """Measure the unfilled fraction of the user-item matrix.

        Returns:
            float: One minus the record count divided by both vocabulary sizes.
        """
        return 1 - self.inter_num / self.user_num / self.item_num

    def _check_field(self, *field_names):
        """Given a name of attribute, check if it's exist.

        Args:
            *field_names (str): Fields to be checked.
        """
        for field_name in field_names:
            if getattr(self, field_name, None) is None:
                raise ValueError(f'{field_name} isn\'t set.')

    def join(self, df):
        """Attach available side features by user and item ID.

        Args:
            df (Interaction): Batch containing user or item identifiers.

        Returns:
            Interaction: The supplied batch with matched columns.
        """
        if self.user_feat is not None and self.uid_field in df:
            df.update(self.user_feat[df[self.uid_field]])
        if self.item_feat is not None and self.iid_field in df:
            df.update(self.item_feat[df[self.iid_field]])
        return df

    def __getitem__(self, index, join=True):
        """Slice interactions and optionally join side features."""
        df = self.inter_feat[index]
        return self.join(df) if join else df

    def __len__(self):
        """Count the current interaction rows."""
        return len(self.inter_feat)

    def __repr__(self):
        """Return the same dataset summary as str."""
        return self.__str__()

    def __str__(self):
        """Summarize raw rows or fitted feature statistics."""
        if not self.field2id_token:
            return f"{self.dataset_name}: {len(self.inter_feat)} raw rows before fitting fold encoders"
        info = [set_color(self.dataset_name, 'pink')]
        if self.uid_field:
            info.extend([
                set_color('The number of users', 'blue') + f': {self.user_num}',
                set_color('Average actions of users', 'blue') + f': {self.avg_actions_of_users}'
            ])
        if self.iid_field:
            info.extend([
                set_color('The number of items', 'blue') + f': {self.item_num}',
                set_color('Average actions of items', 'blue') + f': {self.avg_actions_of_items}'
            ])

        info.append(set_color('The number of inters', 'blue') + f': {self.inter_num}')
        if self.uid_field and self.iid_field:
            info.append(set_color('The sparsity of the dataset', 'blue') + f': {self.sparsity * 100}%')
        fields = list(self.field2type)
        info.append(set_color('Remain Fields', 'blue') + f': {fields}')

        if self.ucid_field in fields:
            fields.remove(self.ucid_field)
        if self.config['LABEL_FIELD'] in fields:
            fields.remove(self.config['LABEL_FIELD'])

        for i in range(3, len(fields)):
            dim = fields[i]
            if dim == self.config['CONTEXT_SITUATION_FIELD']:
                continue
            n_dim = self.num(dim)
            conditions = self.unique(dim)
            msghead = "Context dimension - "+dim+ ": "+ str(n_dim) + " values: "
            info.append(set_color(msghead, 'blue') + f': {conditions}')

        return '\n'.join(info)

    def copy(self, new_inter_feat):
        """Replace the interactions in a shallow dataset copy.

        Args:
            new_inter_feat (Interaction): Rows to use in the derived dataset.

        Returns:
            Dataset: View sharing metadata with the original.
        """
        nxt = copy.copy(self)
        nxt.inter_feat = new_inter_feat
        return nxt

    def _drop_unused_col(self):
        """Drop columns which are loaded for data preparation but not used in model.
        """
        unused_col = self.config['unused_col']
        if unused_col is None:
            return

        for feat_name, unused_fields in unused_col.items():
            feat = getattr(self, feat_name + '_feat')
            for field in unused_fields:
                if field not in feat:
                    self.logger.warning(
                        f'Field [{field}] is not in [{feat_name}_feat], which can not be set in `unused_col`.'
                    )
                    continue
                self._del_col(feat, field)

    def _grouped_index(self, group_by_list):
        """Collect row positions per grouping key in first appearance order."""
        index = {}
        for i, key in enumerate(group_by_list):
            if key not in index:
                index[key] = [i]
            else:
                index[key].append(i)
        return index.values()

    def _calcu_split_ids(self, tot, ratios):
        """Given split ratios, and total number, calculate the number of each part after splitting.

        Other than the first one, each part is rounded down.

        Args:
            tot (int): Total number.
            ratios (list): List of split ratios. No need to be normalized.

        Returns:
            list: Number of each part after splitting.
        """
        cnt = [int(ratios[i] * tot) for i in range(len(ratios))]
        cnt[0] = tot - sum(cnt[1:])  # David Wang: make sure the sum = tot
        for i in range(1, len(ratios)):
            if cnt[0] <= 1:
                break
            if 0 < ratios[-i] * tot < 1:  # David Wang: make sure each part has at least one
                cnt[-i] += 1
                cnt[0] -= 1
        split_ids = np.cumsum(cnt)[:-1]
        return list(split_ids)

    def split_by_ratio(self, ratios, group_by=None):
        """Partition encoded rows by relative size, optionally within each group.

        Args:
            ratios (sequence): Nonnegative partition weights with a positive sum.
            group_by (str or None): Field name to group rows, or None for a global split.
                Defaults to ``None``.

        Returns:
            list: Dataset views in ratio order.
        """
        self.logger.debug(f'split by ratios [{ratios}], group_by=[{group_by}]')
        tot_ratio = sum(ratios)
        ratios = [_ / tot_ratio for _ in ratios]

        if group_by is None:
            tot_cnt = self.__len__()
            split_ids = self._calcu_split_ids(tot=tot_cnt, ratios=ratios)
            next_index = [range(start, end) for start, end in zip([0] + split_ids, split_ids + [tot_cnt])]
        else:
            grouped_inter_feat_index = self._grouped_index(self.inter_feat[group_by].numpy())
            next_index = [[] for _ in range(len(ratios))]
            for grouped_index in grouped_inter_feat_index:
                tot_cnt = len(grouped_index)
                split_ids = self._calcu_split_ids(tot=tot_cnt, ratios=ratios)
                for index, start, end in zip(next_index, [0] + split_ids, split_ids + [tot_cnt]):
                    index.extend(grouped_index[start:end])

        self._drop_unused_col()
        next_df = [self.inter_feat[index] for index in next_index]
        next_ds = [self.copy(_) for _ in next_df]

        return next_ds

    def split_by_folds(self, folds, group_by=None):
        """Split encoded records with KFold or disjoint GroupKFold groups.

        Use build for the configured within-user protocol.

        Args:
            folds (int): At least two splits and at most the number of rows or groups.
            group_by (str or None): Field name to group rows, or None for a global split.
                Defaults to ``None``.

        Returns:
            dict: One-based fold numbers mapped to train and holdout views.

        Raises:
            ValueError: The requested fold count exceeds the available groups.
        """
        self.logger.debug(f'split by folds [{folds}], group_by=[{group_by}]')
        tot_cnt = self.__len__()
        tot_inds = numpy.arange(0, tot_cnt, 1).reshape(-1)
        folds_ind_dict = {}

        if group_by is None:
            kf = KFold(n_splits=folds, random_state=233, shuffle=True)
            folds_inds = kf.split(tot_inds)
        else:
            groups = self.inter_feat[group_by].numpy()
            unique_group_num = len(np.unique(groups))
            if folds > unique_group_num:
                raise ValueError(
                    f'For grouped CV, n_splits=[{folds}] cannot be greater than the number of unique groups '
                    f'in [{group_by}] which is [{unique_group_num}].'
                )
            gkf = GroupKFold(n_splits=folds)
            folds_inds = gkf.split(tot_inds, groups=groups)

        i = 1
        for train_index, test_index in folds_inds:
            fold_indices = [train_index, test_index]
            folds_ind_dict[i] = fold_indices
            i += 1

        self._drop_unused_col()
        ds_split_dict = {}
        for fold in folds_ind_dict:
            next_index = folds_ind_dict[fold]
            next_df = [self.inter_feat[index] for index in next_index]
            next_ds = [self.copy(_) for _ in next_df]
            ds_split_dict[fold] = next_ds
        return ds_split_dict


    def _split_index_by_leave_one_out(self, grouped_index, leave_one_num):
        """Split indexes by strategy leave one out.

        Args:
            grouped_index (list of list of int): Index to be split.
            leave_one_num (int): Number of parts whose length is expected to be ``1``.

        Returns:
            list: List of index that has been split.
        """
        next_index = [[] for _ in range(leave_one_num + 1)]
        for index in grouped_index:
            index = list(index)
            tot_cnt = len(index)
            legal_leave_one_num = min(leave_one_num, tot_cnt - 1)
            pr = tot_cnt - legal_leave_one_num
            next_index[0].extend(index[:pr])
            for i in range(legal_leave_one_num):
                next_index[-legal_leave_one_num + i].append(index[pr])
                pr += 1
        return next_index

    def leave_one_out(self, group_by, leave_one_mode):
        """Hold back the last one or two records of each group.

        Args:
            group_by (str): Required grouping field.
            leave_one_mode (str): Use valid_and_test for two rows, valid_only or
                test_only for one.

        Returns:
            list: Dataset views for train and requested held-out stages.

        Raises:
            ValueError: No grouping field was supplied.
            NotImplementedError: The mode is unknown.
        """
        self.logger.debug(f'leave one out, group_by=[{group_by}], leave_one_mode=[{leave_one_mode}]')
        if group_by is None:
            raise ValueError('leave one out strategy require a group field')

        grouped_inter_feat_index = self._grouped_index(self.inter_feat[group_by].numpy())
        if leave_one_mode == 'valid_and_test':
            next_index = self._split_index_by_leave_one_out(grouped_inter_feat_index, leave_one_num=2)
        elif leave_one_mode == 'valid_only':
            next_index = self._split_index_by_leave_one_out(grouped_inter_feat_index, leave_one_num=1)
            next_index.append([])
        elif leave_one_mode == 'test_only':
            next_index = self._split_index_by_leave_one_out(grouped_inter_feat_index, leave_one_num=1)
            next_index = [next_index[0], [], next_index[1]]
        else:
            raise NotImplementedError(f'The leave_one_mode [{leave_one_mode}] has not been implemented.')

        self._drop_unused_col()
        next_df = [self.inter_feat[index] for index in next_index]
        next_ds = [self.copy(_) for _ in next_df]
        return next_ds

    def shuffle(self):
        """Randomly reorder the interactions.

        Returns:
            None: Changes row order in place.
        """
        self.inter_feat.shuffle()

    def sort(self, by, ascending=True):
        """Order interactions by feature values.

        Args:
            by (str or list): One or more field names in sort priority order.
            ascending (bool or list): True for ascending, False for descending,
                optionally per field. Defaults to ``True``.

        Returns:
            None: Reorders the interaction table.
        """
        self.inter_feat.sort(by=by, ascending=ascending)

    def build(self):
        """Build FIT and VALID with optional TEST using the configured outer split.

        Returns:
            dict or list: One-based CV folds or a single RS list of partitions.

        Raises:
            ValueError: The grouping or encoding is invalid.
        """
        from deepcarskit.data.folds import build_folds
        return build_folds(self)

    def save(self):
        """Cache the dataset in the configured checkpoint directory.

        Returns:
            None: Writes a local cache with its identity.
        """
        os.makedirs(self.config['checkpoint_dir'], exist_ok=True)
        file = os.path.join(self.config['checkpoint_dir'], f'{self.config["dataset"]}-dataset.pth')
        self.logger.info(set_color('Saving filtered dataset into ', 'pink') + f'[{file}]')
        save_cache(file, "dataset", self, self.config)

    def get_user_feature(self):
        """Obtain side information or generate user IDs.

        Returns:
            Interaction: User features or an ID-only table.
        """
        if self.user_feat is None:
            self._check_field('uid_field')
            return Interaction({self.uid_field: torch.arange(self.user_num)})
        else:
            return self.user_feat

    def get_item_feature(self):
        """Obtain side information or generate item IDs.

        Returns:
            Interaction: Item features or an ID-only table.
        """
        if self.item_feat is None:
            self._check_field('iid_field')
            return Interaction({self.iid_field: torch.arange(self.item_num)})
        else:
            return self.item_feat


    def _create_sparse_matrix(self, df_feat, source_field, target_field, form='coo', value_field=None):
        """Get sparse matrix that describe relations between two fields.

        Source and target should be token-like fields.

        Sparse matrix has shape (``self.num(source_field)``, ``self.num(target_field)``).

        For a row of <src, tgt>, ``matrix[src, tgt] = 1`` if ``value_field`` is ``None``,
        else ``matrix[src, tgt] = df_feat[value_field][src, tgt]``.

        Args:
            df_feat (Interaction): Feature where src and tgt exist.
            source_field (str): Source field: user_id  (added by David Wang)
            target_field (str): Target field: movie_id (added by David Wang)
            form (str, optional): Sparse matrix format. Defaults to ``coo``.
            value_field (str, optional): Data of sparse matrix, which should exist in ``df_feat``.
                Defaults to ``None``. can take rating, rating1, rating2, rating3, rating4 (added by David Wang)

        Returns:
            scipy.sparse: Sparse matrix in form ``coo`` or ``csr``.
        """
        src = df_feat[source_field]
        tgt = df_feat[target_field]
        if value_field is None:
            data = np.ones(len(df_feat))
        else:
            if value_field not in df_feat:
                raise ValueError(f'Value_field [{value_field}] should be one of `df_feat`\'s features.')
            data = df_feat[value_field]
        mat = coo_matrix((data, (src, tgt)), shape=(self.num(source_field), self.num(target_field)))

        if form == 'coo':
            return mat
        elif form == 'csr':
            return mat.tocsr()
        else:
            raise NotImplementedError(f'Sparse matrix format [{form}] has not been implemented.')

    def _create_graph(self, tensor_feat, source_field, target_field, form='dgl', value_field=None):
        """Get graph that describe relations between two fields.

        Source and target should be token-like fields.

        For an edge of <src, tgt>, ``graph[src, tgt] = 1`` if ``value_field`` is ``None``,
        else ``graph[src, tgt] = df_feat[value_field][src, tgt]``.

        Currently, we support graph in `DGL`_ and `PyG`_.

        Args:
            tensor_feat (Interaction): Feature where src and tgt exist.
            source_field (str): Source field
            target_field (str): Target field
            form (str, optional): Library of graph data structure. Defaults to ``dgl``.
            value_field (str, optional): edge attributes of graph, which should exist in ``df_feat``.
                Defaults to ``None``.

        Returns:
            Graph of relations.

        .. _DGL:
            https://www.dgl.ai/

        .. _PyG:
            https://github.com/rusty1s/pytorch_geometric
        """
        src = tensor_feat[source_field]
        tgt = tensor_feat[target_field]

        if form == 'dgl':
            import dgl
            graph = dgl.graph((src, tgt))
            if value_field is not None:
                if isinstance(value_field, str):
                    value_field = {value_field}
                for k in value_field:
                    graph.edata[k] = tensor_feat[k]
            return graph
        elif form == 'pyg':
            from torch_geometric.data import Data
            edge_attr = tensor_feat[value_field] if value_field else None
            graph = Data(edge_index=torch.stack([src, tgt]), edge_attr=edge_attr)
            return graph
        else:
            raise NotImplementedError(f'Graph format [{form}] has not been implemented.')

    def inter_matrix(self, form='coo', value_field=None):
        """Assemble a sparse user-by-item matrix.

        Args:
            form (str): Sparse format, coo for coordinate or csr for compressed rows.
                Defaults to ``'coo'``.
            value_field (str or None): Numeric interaction field, or None for unit
                weights. Defaults to ``None``.

        Returns:
            scipy.sparse.spmatrix: Interaction weights indexed by user and item.

        Raises:
            ValueError: An ID field or the requested weight is missing.
            NotImplementedError: The sparse format is unsupported.
        """
        if not self.uid_field or not self.iid_field:
            raise ValueError('dataset does not exist uid/iid, thus can not converted to sparse matrix.')
        return self._create_sparse_matrix(self.inter_feat, self.uid_field, self.iid_field, form, value_field)

    def _history_matrix(self, row, value_field=None):
        """Get dense matrix describe user/item's history interaction records.

        ``history_matrix[i]`` represents ``i``'s history interacted item_id.

        ``history_value[i]`` represents ``i``'s history interaction records' values.
            ``0`` if ``value_field = None``.

        ``history_len[i]`` represents number of ``i``'s history interaction records.

        ``0`` is used as padding.

        Args:
            row (str): ``user`` or ``item``.
            value_field (str, optional): Data of matrix, which should exist in ``self.inter_feat``.
                Defaults to ``None``.

        Returns:
            tuple:
                - History matrix (torch.Tensor): ``history_matrix`` described above.
                - History values matrix (torch.Tensor): ``history_value`` described above.
                - History length matrix (torch.Tensor): ``history_len`` described above.
        """
        self._check_field('uid_field', 'iid_field')

        user_ids, item_ids = self.inter_feat[self.uid_field].numpy(), self.inter_feat[self.iid_field].numpy()
        if value_field is None:
            values = np.ones(len(self.inter_feat))
        else:
            if value_field not in self.inter_feat:
                raise ValueError(f'Value_field [{value_field}] should be one of `inter_feat`\'s features.')
            values = self.inter_feat[value_field].numpy()

        if row == 'user':
            row_num, max_col_num = self.user_num, self.item_num
            row_ids, col_ids = user_ids, item_ids
        else:
            row_num, max_col_num = self.item_num, self.user_num
            row_ids, col_ids = item_ids, user_ids

        history_len = np.zeros(row_num, dtype=np.int64)
        for row_id in row_ids:
            history_len[row_id] += 1

        col_num = np.max(history_len)
        if col_num > max_col_num * 0.2:
            self.logger.warning(
                f'Max value of {row}\'s history interaction records has reached '
                f'{col_num / max_col_num * 100}% of the total.'
            )

        history_matrix = np.zeros((row_num, col_num), dtype=np.int64)
        history_value = np.zeros((row_num, col_num))
        history_len[:] = 0
        for row_id, value, col_id in zip(row_ids, values, col_ids):
            history_matrix[row_id, history_len[row_id]] = col_id
            history_value[row_id, history_len[row_id]] = value
            history_len[row_id] += 1

        return torch.LongTensor(history_matrix), torch.FloatTensor(history_value), torch.LongTensor(history_len)

    def history_item_matrix(self, value_field=None):
        """Collect item histories for every user.

        Args:
            value_field (str or None): Numeric interaction field, or None for unit
                weights. Defaults to ``None``.

        Returns:
            tuple: Padded item IDs, values and unpadded lengths as tensors.

        Raises:
            ValueError: The weight field is missing.
        """
        return self._history_matrix(row='user', value_field=value_field)

    def history_user_matrix(self, value_field=None):
        """Collect user histories for every item.

        Args:
            value_field (str or None): Numeric interaction field, or None for unit
                weights. Defaults to ``None``.

        Returns:
            tuple: Padded user IDs, values and unpadded lengths as tensors.

        Raises:
            ValueError: The weight field is missing.
        """
        return self._history_matrix(row='item', value_field=value_field)

    def get_preload_weight(self, field):
        """Access a preloaded feature matrix.

        Args:
            field (str): Registered feature name.

        Returns:
            numpy.ndarray: Weights sorted by internal token ID.

        Raises:
            ValueError: No weights were loaded for this field.
        """
        if field not in self._preloaded_weight:
            raise ValueError(f'Field [{field}] not in preload_weight')
        return self._preloaded_weight[field]

    def _dataframe_to_interaction(self, data):
        """Convert :class:`pandas.DataFrame` to :class:`~deepcarskit.data.interaction.Interaction`.

        Args:
            data (pandas.DataFrame): data to be converted.

        Returns:
            :class:`~recbole.data.interaction.Interaction`: Converted data.
        """
        new_data = {}
        for k in data:
            # pandas may expose a read-only view. Tensor storage must be writable.
            value = data[k].to_numpy(copy=True)
            ftype = self.field2type[k]
            if ftype == FeatureType.TOKEN:
                new_data[k] = torch.LongTensor(value)
            elif ftype == FeatureType.FLOAT:
                new_data[k] = torch.FloatTensor(value)
            elif ftype == FeatureType.TOKEN_SEQ:
                seq_data = [torch.LongTensor(np.array(d[:self.field2seqlen[k]], copy=True)) for d in value]
                new_data[k] = rnn_utils.pad_sequence(seq_data, batch_first=True)
            elif ftype == FeatureType.FLOAT_SEQ:
                seq_data = [torch.FloatTensor(np.array(d[:self.field2seqlen[k]], copy=True)) for d in value]
                new_data[k] = rnn_utils.pad_sequence(seq_data, batch_first=True)
        return Interaction(new_data)
