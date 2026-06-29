from coffea.util import load
import awkward as ak
import numpy as np

df = load("/cms/data/tefthymi/boostedttX/configs/DiLepton_2024/DiLepton_2024/Test2/output_all.coffea")
columns = df["columns"]

print(f"{'Sample':<26} {'NEvt':>5} {'AvgTruth':>9} {'AvgMatched':>11} {'PerPartonEff':>13} {'PerEventEff':>12}")
print("-" * 90)

for sample in columns.keys():
    for dataset in columns[sample].keys():
        cat_data = columns[sample][dataset]["btag_mask"]
        if "nominal" in cat_data:
            cat_data = cat_data["nominal"]

        if "Parton_N" not in cat_data or "JetGood_N" not in cat_data or "JetGoodMatched_dRMatchedJet" not in cat_data:
            continue

        n_parton = np.asarray(cat_data["Parton_N"].value)
        n_jetgood = np.asarray(cat_data["JetGood_N"].value)
        prov_flat = np.asarray(cat_data["Parton_provenance"].value)
        dR_flat = np.asarray(cat_data["JetGoodMatched_dRMatchedJet"].value)

        prov = ak.unflatten(prov_flat, n_parton)
        dR = ak.unflatten(dR_flat, n_jetgood)

        # truth: number of "real" partons (exclude radiation/-1) per event
        n_truth = ak.sum(prov != -1, axis=1)

        # matched: number of jets per event with a valid dR match (not -999)
        is_matched_jet = dR != -999
        n_matched = ak.sum(is_matched_jet, axis=1)

        nevt = len(n_parton)
        avg_truth = ak.mean(n_truth)
        avg_matched = ak.mean(n_matched)

        # per-parton efficiency: total matched jets / total truth partons (capped comparison)
        per_parton_eff = ak.sum(n_matched) / ak.sum(n_truth) if ak.sum(n_truth) > 0 else float("nan")

        # per-event efficiency: fraction of events where matched count >= truth count
        per_event_eff = ak.mean(n_matched >= n_truth)

        print(f"{sample:<26} {nevt:>5} {avg_truth:>9.2f} {avg_matched:>11.2f} {per_parton_eff:>13.3f} {per_event_eff:>12.3f}")
