from collections import defaultdict
import numpy as np


class CandidateMetrics:
    """Top-to-horizontal pre-Hungarian scores, restricted to unambiguous test frames."""
    def __init__(self):
        self.sums = defaultdict(float)
        self.counts = defaultdict(int)

    def add(self, name, values):
        self.sums[name] += float(np.sum(values))
        self.counts[name] += int(np.size(values))

    def update(self, last, observations):
        if last is None:
            return
        order, scores, reliability = last
        labels = [np.asarray(o[3]) for o in observations]
        if any(len(np.unique(ids)) != len(ids) for ids in labels):
            return
        a,b = [ids[idx] for ids,idx in zip(labels,order)]
        correct = a[:,None] == b
        high = scores >= .5
        self.add('wrong_fraction_of_high_pairs', ~correct[high])
        present = correct.any(1)
        hit = correct[np.arange(len(a)),scores.argmax(1)]
        self.add('top1', hit[present])
        h = np.asarray(observations[0][1])[order[0],3]
        self.add('top1_top_height_lt32',hit[present & (h<32)])
        if reliability is not None:
            weak = (reliability * correct).sum(1) < .1
            self.add('top1_low_color_reliability',hit[present & weak])
        if len(b)>1:
            margin = (scores*correct).sum(1) - np.where(correct,-np.inf,scores).max(1)
            self.add('correct_minus_best_wrong',margin[present])

    def result(self):
        return {k:{'value':self.sums[k]/n if n else None,'count':n} for k,n in self.counts.items()}


class PairedCandidateMetrics:
    """Compare both score matrices on the same post-NMS, pre-Hungarian pairs."""
    def __init__(self, threshold):
        self.threshold = threshold
        self.raw = CandidateMetrics()
        self.calibrated = CandidateMetrics()
        self.changes = CandidateMetrics()

    def update(self, last, raw, observations):
        if last is None:
            return
        order, corrected, _ = last
        ids = [np.asarray(obs[3])[idx] for obs,idx in zip(observations, order)]
        if any(len(np.unique(obs[3])) != len(obs[3]) for obs in observations):
            return
        self.raw.update((order, raw, None), observations)
        self.calibrated.update(last, observations)
        target = ids[0][:, None] == ids[1][None, :]
        self.changes.add('wrong_edges_promoted', (corrected[~target] >= self.threshold) &
                         (raw[~target] < self.threshold))
        self.changes.add('wrong_edges_suppressed', (corrected[~target] < self.threshold) &
                         (raw[~target] >= self.threshold))
        self.changes.add('true_edges_recovered', (corrected[target] >= self.threshold) &
                         (raw[target] < self.threshold))
        self.changes.add('true_edges_lost', (corrected[target] < self.threshold) &
                         (raw[target] >= self.threshold))
        for direction, truth, before, after in (
            ('top_to_hor', target, raw, corrected), ('hor_to_top', target.T, raw.T, corrected.T)
        ):
            present = truth.any(axis=1)
            row = np.arange(len(truth))
            hit_before = truth[row, before.argmax(axis=1)][present]
            hit_after = truth[row, after.argmax(axis=1)][present]
            self.changes.add(f'{direction}_wrong_to_correct_top1', ~hit_before & hit_after)
            self.changes.add(f'{direction}_correct_to_wrong_top1', hit_before & ~hit_after)
            absent = ~present
            self.changes.add(f'{direction}_absent_row_false_accept_base',
                             before[absent].max(axis=1) >= self.threshold)
            self.changes.add(f'{direction}_absent_row_false_accept_calibrated',
                             after[absent].max(axis=1) >= self.threshold)

    def result(self):
        return {'base': self.raw.result(), 'calibrated': self.calibrated.result(), 'transitions': {
            key: {'numerator': int(self.changes.sums[key]), 'denominator': item['count'], 'rate': item['value']}
            for key,item in self.changes.result().items()}}

