import unittest

import numpy as np

from tools.mattress_metrics import conditional_roc, evaluate_method, target_ap50, target_iou


def prediction(box, score):
    return {"bbox_2d":box,"ranking_score":score,"confidence":None,"label":"unclassified"}


class MattressMetricTests(unittest.TestCase):
    def test_iou_empty_identity_and_disjoint(self):
        np.testing.assert_array_equal(target_iou([[0,0,10,10],[20,20,30,30]],[0,0,10,10]),[1,0])
        self.assertEqual(target_iou([],[0,0,10,10]).size,0)

    def test_missing_targets_limit_recall_and_duplicates_are_false_positives(self):
        targets={1:[0,0,10,10],2:[0,0,10,10]}
        frames={1:[prediction([0,0,10,10],.9),prediction([0,0,10,10],.8)],2:[]}
        ap,recall,precision=target_ap50(frames,targets)
        self.assertAlmostEqual(ap,51/101)
        self.assertEqual(recall.tolist(),[.5,.5])
        self.assertEqual(precision.tolist(),[1,.5])
        self.assertEqual(evaluate_method(frames,targets)['localization_recall50'],.5)

    def test_higher_ranked_false_positive_lowers_ap_and_top1(self):
        targets={1:[0,0,10,10]}
        frames={1:[prediction([20,20,30,30],.99),prediction([0,0,10,10],.9)]}
        result=evaluate_method(frames,targets)
        self.assertEqual(result['target_ap50_by_ranking_score'],.5)
        self.assertEqual(result['top1_localization_recall50'],0)

    def test_no_proposals_is_a_miss_not_a_perfect_ood_score(self):
        result=evaluate_method({1:[]},{1:[0,0,10,10]})
        self.assertEqual(result['localization_recall50'],0)
        self.assertEqual(result['target_ap50_by_ranking_score'],0)
        self.assertIsNone(result['conditional_auroc'])
        self.assertIsNone(result['conditional_fpr95'])

    def test_detector_confidence_ap_is_separate_from_rejection_ranking(self):
        target=prediction([0,0,10,10],.1)
        target['confidence']=.9
        other=prediction([20,20,30,30],.9)
        other['confidence']=.1
        result=evaluate_method({1:[target,other]},{1:[0,0,10,10]})
        self.assertEqual(result['target_ap50_by_ranking_score'],.5)
        self.assertEqual(result['target_ap50_by_confidence'],1)
        self.assertEqual(result['confidence_sensitivity_recall50']['0.7'],1)

    def test_ambiguous_partial_target_ignored_for_conditional_roc(self):
        frames={1:[prediction([0,0,10,10],.9),prediction([20,20,30,30],.1),
                   prediction([0,0,3,10],.5)]}
        result=conditional_roc(frames,{1:[0,0,10,10]})
        self.assertEqual(result['ambiguous_ignored'],1)
        self.assertEqual(result['positives'],1)
        self.assertEqual(result['negatives'],1)
        self.assertEqual(result['auroc'],1)
        self.assertEqual(result['fpr95'],0)


if __name__=='__main__':
    unittest.main()
