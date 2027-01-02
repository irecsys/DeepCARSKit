# @Time   : 2020/10/21
# @Author : Kaiyuan Li
# @email  : tsotfsk@outlook.com

# UPDATE
# @Time   : 2020/10/21, 2021/8/29
# @Author : Kaiyuan Li, Zhichao Feng
# @email  : tsotfsk@outlook.com, fzcbupt@gmail.com

# UPDATE:
# @Time   : 2021/12
# @Author : Yong Zheng
# @Notes  : made light changes to adapt it for CARS

"""Define extension points for ranking and prediction metrics."""
import numpy
import torch
from deepcarskit._vendor.recbole.utils import EvaluatorType


class AbstractMetric(object):
    """Define the interface for deriving named metrics from collected data."""
    smaller = False

    def __init__(self, config):
        """Store the configured precision for metric display.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.
        """
        self.decimal_place = config['metric_decimal_place']

    def calculate_metric(self, dataobject):
        """Compute the metric for a completed stage in a concrete implementation.

        Args:
            dataobject (DataStruct): Collected scores, labels or ranked hits for a single
                stage.

        Returns:
            dict: Metric names mapped to scalar results.

        Raises:
            NotImplementedError: The subclass has not supplied a calculation.
        """
        raise NotImplementedError('Method [calculate_metric] should be implemented.')


class TopkMetric(AbstractMetric):
    """Collect hits and retain unrounded query values for each rank."""
    metric_type = EvaluatorType.RANKING
    metric_need = ['uc', 'rec.topk']

    def __init__(self, config):
        """Set ranking cutoffs and initialize per-query storage.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.
        """
        super().__init__(config)
        self.config = config
        self.topk = config['topk']
        self.last_per_uc = None


    def used_info(self, dataobject):
        """Separate the final truth-size column from the ranked hit matrix.

        Args:
            dataobject (DataStruct): Collected scores, labels or ranked hits for a single
                stage.

        Returns:
            tuple: Boolean hit matrix and integer counts, one per query.
        """
        rec_mat = dataobject.get('rec.topk')
        topk_idx, pos_len_list = torch.split(rec_mat, [max(self.topk), 1], dim=1)
        return topk_idx.to(torch.bool).numpy(), pos_len_list.squeeze(-1).numpy()

    def topk_result(self, metric, value):
        """Save the per-query grid and summarize the requested cutoffs.

        Args:
            metric (str): Output name for the metric.
            value (numpy.ndarray): Per-query values from rank one through the maximum
                cutoff.

        Returns:
            dict: Rounded means keyed by metric name and rank.
        """
        self.last_per_uc = value.copy()

        metric_dict = {}
        avg_result = value.mean(axis=0)
        for k in self.topk:
            key = '{}@{}'.format(metric, k)
            metric_dict[key] = round(avg_result[k - 1], self.decimal_place)
        return metric_dict

    def metric_info(self, pos_index, pos_len=None):
        """Define the per-query ranking calculation for subclasses.

        Args:
            pos_index (numpy.ndarray): Boolean matrix of hits by query and rank.
            pos_len (numpy.ndarray or None): Relevant item counts when required by the
                metric. Defaults to ``None``.

        Returns:
            numpy.ndarray: Scores at consecutive ranks.

        Raises:
            NotImplementedError: The subclass must supply its own metric implementation.
        """
        raise NotImplementedError('Method [metric_info] of top-k metric should be implemented.')

    def get_per_uc(self):
        """Read the last per-query grid before averaging.

        Returns:
            numpy.ndarray or None: Stored values when available.
        """
        return self.last_per_uc


class LossMetric(AbstractMetric):
    """Define scalar metrics for aligned predictions and labels."""
    metric_type = EvaluatorType.VALUE
    metric_need = ['rec.score', 'data.label']

    def __init__(self, config):
        """Store task settings for pointwise metrics.

        Args:
            config (CARSConfig): Resolved settings for the current dataset, model and
                task.
        """
        super().__init__(config)
        self.config = config

    def used_info(self, dataobject):
        """Extract pointwise evaluation inputs.

        Args:
            dataobject (DataStruct): Collected scores, labels or ranked hits for a single
                stage.

        Returns:
            tuple: Prediction and ground-truth arrays without the trailing unit dimension.
        """
        preds = dataobject.get('rec.score')
        trues = dataobject.get('data.label')

        return preds.squeeze(-1).numpy(), trues.squeeze(-1).numpy()

    def output_metric(self, metric, dataobject):
        """Calculate a pointwise metric and round it for display.

        Args:
            metric (str): Output name for the metric.
            dataobject (DataStruct): Collected scores, labels or ranked hits for a single
                stage.

        Returns:
            dict: Single metric name and its value.
        """
        preds, trues = self.used_info(dataobject)
        result = self.metric_info(preds, trues)
        result=round(result, self.decimal_place)
        return {metric: result}

    def metric_info(self, preds, trues):
        """Define the scalar prediction metric for subclasses.

        Args:
            preds (numpy.ndarray): Predicted scores in record order.
            trues (numpy.ndarray): Ground truth aligned with the predictions.

        Returns:
            float: Aggregate score for all supplied records.

        Raises:
            NotImplementedError: The subclass must supply its own metric implementation.
        """
        raise NotImplementedError('Method [metric_info] of loss-based metric should be implemented.')
