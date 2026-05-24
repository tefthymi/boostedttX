import math
import awkward as ak
import numpy as np
from coffea.nanoevents.methods import vector

deltaR = (lambda obj1_, obj2_: ak.flatten(obj1_.metric_table(obj2_)))

def ak4_truncate(events):
    ZHCand = events.FatJetSorted[:,0]
    ak4 = events.JetGood
    ZH_ak4_dr = deltaR(ZHCand, ak4)
    ak4_truncated = ak4[ZH_ak4_dr > 0.8]
    events["JetGoodTruncated"] = ak4_truncated

def zh_helper(events):
    ZHCand = events.FatJetSorted[:,0]
    ak4 = events.JetGood
    ak8 = events.FatJetGood
    bjet = events.bJetGood
    qjet = events.qJetGood
    lep = events.LeptonGood
    met = events.PuppiMET

    events['ZH_pt'] = ZHCand.pt
    events['ZH_M'] = (ZHCand.globalParT3_massCorrX2p * ZHCand.mass * (1-ZHCand.rawFactor))
    events['MET_pt'] = met.pt
    events["ZH_bbvLscore"] = ZHCand.btagBB

    ZH_b_dr = deltaR(ZHCand, bjet)
    ZH_q_dr = deltaR(ZHCand, qjet)
    ZH_ak4_dr = deltaR(ZHCand, ak4)

    n_b_outZhbb = ak.sum(ZH_b_dr > 0.8, axis = 1)
    n_b_inZhbb = ak.sum(ZH_b_dr <= 0.8, axis = 1)

    n_q_outZhbb = ak.sum(ZH_q_dr > 0.8, axis = 1)
    n_q_inZhbb = ak.sum(ZH_q_dr <= 0.8, axis = 1)

    n_ak4_outZhbb = ak.sum(ZH_ak4_dr > 0.8, axis = 1)

    events["n_b_inZH"] = n_b_inZhbb
    events["n_b_outZH"] = n_b_outZhbb
    events["n_q_inZH"] = n_q_inZhbb
    events["n_q_outZH"] = n_q_outZhbb
    events["n_ak4_outZH"] = n_ak4_outZhbb

    events["n_ak4jets"] = ak.count(ak4.pt, axis=1)
