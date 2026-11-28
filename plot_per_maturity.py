import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from fft_pricer import FFTPricer
from model_calibration import Fitter

data = pd.read_csv("cleaned_data.csv", parse_dates=["exdate"])
rates = pd.read_csv("calibrated_parameters.csv", parse_dates=["maturity"])
pricer = FFTPricer(S=3094.04, q=float(rates["calibrated_q"].iloc[0]),
                       rates=dict(zip(rates["maturity"], rates["calibrated_r"])))
fitter = Fitter(pricer, data)
joint = pd.read_csv("iv_rmse_by_maturity.csv", index_col=0, parse_dates=True)

rows = []
for exdate, sub in fitter.data.groupby("exdate"):
    sub = sub.reset_index(drop=True)
    T = sub["time_to_maturity"].iloc[0]
    out = {"exdate": exdate.date(), "T": round(T, 2), "n": len(sub)}
    for model in ("VG", "CGMY"):
        res = fitter.fit(model, "VEGA", data=sub, verbose=False)
        iv = fitter.model_ivs(model, res["x"], sub)
        out[f"{model} alone"] = 100 * np.sqrt(np.nanmean((iv - sub["iv_mkt"]) ** 2))
        out[f"{model} joint"] = joint.loc[pd.Timestamp(exdate), f"{model} VEGA"]
        for name, val in zip(fitter.PARAMS[model], res["x"]):
            out[f"{model}_{name}"] = val
    rows.append(out)
    print(out["exdate"], {k: round(v, 3) for k, v in out.items() if isinstance(v, float)})

table = pd.DataFrame(rows)
table.to_csv("per_maturity_fits.csv", index=False)
res = pd.read_csv("calibration_results.csv")
nu_joint = res[(res.model == "VG") & (res.loss == "VEGA")]["nu"].iloc[0]
grey, blue, orange, green, purple = "#55534e", "#2a78d6", "#eb6834", "#55ac2f", "#6741ca"

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
a.plot(table["T"], table["CGMY joint"], color=orange, lw=2, ls="--", marker="o", ms=4, label="CGMY, joint fit")
a.plot(table["T"], table["CGMY alone"], color=green, lw=2, marker="o", ms=4, label="CGMY, per maturity")
a.plot(table["T"], table["VG joint"], color=purple, lw=2, ls="--", marker="s", ms=4, label="VG, joint fit")
a.plot(table["T"], table["VG alone"], color=blue, lw=2, marker="s", ms=4, label="VG, per maturity")
a.set_xlabel("Time to maturity T (years)", fontsize=9); a.set_ylabel("IV RMSE (vol points)", fontsize=9)
a.set_title("(a) Joint vs per-maturity calibration (VEGA loss)", fontsize=10)
a.legend(frameon=False, fontsize=8)
b.plot(table["T"], table["VG_nu"], color=blue, lw=2, marker="s", ms=4, label=r"$\nu$ fitted per maturity")
b.axhline(nu_joint, color=grey, lw=1.5, ls="--", label=rf"$\nu$ from joint fit ({nu_joint:.2f})")
b.set_xlabel("Time to maturity T (years)", fontsize=9); b.set_ylabel(r"VG $\nu$", fontsize=9)
b.set_title(r"(b) VG kurtosis parameter $\nu$ by maturity", fontsize=10)
b.legend(frameon=False, fontsize=8)
for ax in (a, b):
    ax.grid(color="#e4e3df", lw=0.6); ax.tick_params(labelsize=8)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("per_maturity.pdf")
fig.savefig("per_maturity.png", dpi=150)
print("saved per_maturity.pdf/.png")