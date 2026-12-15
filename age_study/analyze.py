# Compare decision selectors using an already-scored observation-age grid. Fit on train, select
# settings on validation, and report the specified split.
# Use python -m age_study.analyze --help. Reads scored JSONL and writes tables and figures using
# pandas, scikit-learn, and Matplotlib.
# Unit checks: age_study/tests/test_selector_analysis.py covers fitting, decision selection,
# training-only token estimates, and paired trajectory resampling.

"""Step 4: fit selectors on train, tune on val, report on test. No LLM calls.

Policies (each picks fast or deliberate per decision row):
  always_fast, always_deliberate          fixed references
  difficulty_tree                         complexity features + E/H tier only
  timing_heuristic                        deliberate iff age + E[delib delay] <= theta
  rate_tree   (ablation: no age)          complexity + update-rate features
  age_aware_tree (proposed)               complexity + rate + age features
  random_matched                          same deliberate share as age_aware_tree
  oracle                                  hindsight best mode (upper bound)
TA question (interruption instead of choosing up front):
  interrupt_deadline                      always think, force an answer after k turns
  interrupt_oracle                        hindsight best cut point (upper bound)

All selectors are frozen on train/val before test is read. Confidence intervals
are paired, bootstrapped over trajectory clusters (snapshots from one rollout
are not independent).

    python -m age_study.analyze --data age_study/data --out age_study/results
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, export_text, plot_tree

from age_study.common import (AGES, COMPLEXITY_COLS, INTERRUPT_CUTS, RATE_NAMES, RATES,
                              TIMING_COLS, timing_features)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRAY, INK, INK2 = "#b8b8b8", "#191919", "#666666"
RATE_COLS = ["update_rate", "exp_delib_delay"]
AGE_COLS = ["age_turns", "exp_age_at_exec"]
FEATURE_SETS = {
    "difficulty_tree": COMPLEXITY_COLS + ["is_hard"],
    "rate_tree": COMPLEXITY_COLS + ["is_hard"] + RATE_COLS,
    "age_only_tree": COMPLEXITY_COLS + ["is_hard"] + ["age_turns"],
    "age_aware_tree": COMPLEXITY_COLS + ["is_hard"] + RATE_COLS + AGE_COLS,
}
N_BOOT = 2000


def load(data):
    with (Path(data) / "scored.jsonl").open(encoding="utf-8") as scored:
        rows = [json.loads(line) for line in scored]
    mean_delib = float(np.mean([r["cands"]["deliberate"]["tokens"] for r in rows
                                if r["split"] == "train"]))
    recs = []
    for r in rows:
        c = r["cands"]
        rec = dict(id=r["id"], split=r["split"], source=r["source"], difficulty=r["difficulty"],
                   is_hard=int(r["difficulty"] == "H"), rate=r["rate"], age=r["age"],
                   **r["features"], **timing_features(r["age"], r["rate"], mean_delib))
        for name, v in c.items():
            rec[f"u_{name}"] = v["utility"]
            rec[f"tok_{name}"] = v["tokens"]
            rec[f"coll_{name}"] = int(v["collisions"] > 0)
            rec[f"stale_{name}"] = int(v["stale"])
            rec[f"act_{name}"] = v["action"]
            rec[f"delay_{name}"] = v["delay"]
        rec["paused_fast"], rec["paused_delib"] = r["paused"]["fast"], r["paused"]["deliberate"]
        recs.append(rec)
    df = pd.DataFrame(recs)
    df["gain"] = df["u_deliberate"] - df["u_fast"]
    return df, mean_delib


def apply_choice(df, choose_delib):
    """Per-row outcome of a fast/deliberate choice vector."""
    d = np.asarray(choose_delib, dtype=bool)
    return pd.DataFrame(dict(
        u=np.where(d, df["u_deliberate"], df["u_fast"]),
        tok=np.where(d, df["tok_deliberate"], df["tok_fast"]),
        coll=np.where(d, df["coll_deliberate"], df["coll_fast"]),
        delib=d.astype(int), source=df["source"].values), index=df.index)


def fit_tree(train, val, cols):
    best = None
    for depth in (1, 2, 3):
        for leaf in (10, 20, 40):
            for margin in (0.0, 0.25, 0.5):
                m = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=0)
                m.fit(train[cols], train["gain"])
                score = apply_choice(val, m.predict(val[cols]) > margin)["u"].mean()
                key = (score, -depth)            # prefer the shallower tree on ties
                if best is None or key > best[0]:
                    best = (key, m, dict(depth=depth, min_leaf=leaf, margin=margin))
    _, m, hp = best
    return m, hp


def tune_threshold(val):
    grid = np.unique(np.round(val["exp_age_at_exec"], 3))
    grid = np.concatenate([[-1], grid])
    scores = [apply_choice(val, val["exp_age_at_exec"] <= t)["u"].mean() for t in grid]
    return float(grid[int(np.argmax(scores))])


def interrupt_choice(df, k):
    """Always think; force an answer once k turns of deliberation have passed."""
    out = []
    for _, r in df.iterrows():
        budget = k * r["rate"]
        if budget >= r["tok_deliberate"]:
            name = "deliberate"
        else:
            cuts = [c for c in INTERRUPT_CUTS if c <= budget]
            name = f"cut{max(cuts)}" if cuts else "fast"
        out.append(name)
    return out


def outcome_of(df, names):
    idx = np.arange(len(df))
    get = lambda p: np.array([df[f"{p}_{n}"].values[i] for i, n in zip(idx, names)])
    return pd.DataFrame(dict(u=get("u"), tok=get("tok"), coll=get("coll"),
                             delib=[int(n != "fast") for n in names],
                             source=df["source"].values), index=df.index)


def cluster_boot(diff, clusters, rng, n=N_BOOT):
    """Paired difference mean with a 95% CI bootstrapped over trajectory clusters."""
    s = pd.DataFrame(dict(d=diff, c=clusters)).groupby("c")["d"].agg(["sum", "count"])
    sums, counts = s["sum"].values, s["count"].values
    k = len(s)
    draws = rng.integers(0, k, size=(n, k))
    boots = sums[draws].sum(1) / counts[draws].sum(1)
    return float(diff.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def summarize(name, o):
    return dict(policy=name, utility=o["u"].mean(), collision_rate=o["coll"].mean(),
                deliberate_share=o["delib"].mean(), mean_tokens=o["tok"].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="age_study/data")
    ap.add_argument("--out", default="age_study/results")
    ap.add_argument("--split", default="test", help="report split (use val while developing)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    df, mean_delib = load(args.data)
    train, val, test = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    rep = {"train": train, "val": val, "test": test}[args.split]
    synthetic = Path(args.data, "calls.jsonl").read_text().find('"synthetic": true') >= 0
    R = dict(synthetic_data=synthetic, report_split=args.split, n_rows=dict(
        train=len(train), val=len(val), test=len(test)),
        n_snapshots={s: int(df[df.split == s]["id"].nunique()) for s in ("train", "val", "test")},
        mean_delib_tokens_train=mean_delib)

    # ---- Gate checks (Week 3 / Week 7 in the mentor plan)
    snaps = df.drop_duplicates("id")
    R["paused_control"] = dict(
        fast=snaps["paused_fast"].mean(), deliberate=snaps["paused_delib"].mean(),
        diff_ci=cluster_boot((snaps["paused_delib"] - snaps["paused_fast"]).values,
                             snaps["source"].values, rng))
    R["headroom"] = dict(
        share_rows_modes_differ=float((df["gain"] != 0).mean()),
        share_delib_better=float((df["gain"] > 0).mean()),
        share_fast_better=float((df["gain"] < 0).mean()))

    # ---- Fixed policies; preferred fixed policy picked on VAL
    fixed = {"always_fast": np.zeros(len(val), bool), "always_deliberate": np.ones(len(val), bool)}
    best_fixed = max(fixed, key=lambda k: apply_choice(val, fixed[k])["u"].mean())
    R["best_fixed_on_val"] = best_fixed

    choices = {"always_fast": np.zeros(len(rep), bool),
               "always_deliberate": np.ones(len(rep), bool)}
    trees = {}
    for name, cols in FEATURE_SETS.items():
        m, hp = fit_tree(train, val, cols)
        trees[name] = (m, cols, hp)
        choices[name] = m.predict(rep[cols]) > hp["margin"]
    theta = tune_threshold(val)
    R["timing_heuristic_theta_turns"] = theta
    choices["timing_heuristic"] = rep["exp_age_at_exec"].values <= theta
    choices["oracle"] = rep["gain"].values > 0

    outcomes = {k: apply_choice(rep, v) for k, v in choices.items()}
    # Random matched compute: same deliberate share as the proposed tree.
    p = outcomes["age_aware_tree"]["delib"].mean()
    draws = [apply_choice(rep, rng.random(len(rep)) < p) for _ in range(200)]
    outcomes["random_matched"] = pd.DataFrame(dict(
        u=np.mean([d["u"] for d in draws], 0), tok=np.mean([d["tok"] for d in draws], 0),
        coll=np.mean([d["coll"] for d in draws], 0), delib=np.full(len(rep), p),
        source=rep["source"].values))

    # ---- TA question: interrupt instead of choosing up front
    best_k = max((1, 2, 4, 8), key=lambda k: outcome_of(val, interrupt_choice(val, k))["u"].mean())
    R["interrupt_deadline_turns"] = best_k
    outcomes["interrupt_deadline"] = outcome_of(rep, interrupt_choice(rep, best_k))
    cut_names = ["fast"] + [f"cut{c}" for c in INTERRUPT_CUTS] + ["deliberate"]
    best_cut = rep[[f"u_{n}" for n in cut_names]].values.argmax(1)
    outcomes["interrupt_oracle"] = outcome_of(rep, [cut_names[i] for i in best_cut])

    order = ["always_fast", "always_deliberate", "difficulty_tree", "timing_heuristic",
             "rate_tree", "age_only_tree", "age_aware_tree", "random_matched",
             "interrupt_deadline", "interrupt_oracle", "oracle"]
    table = pd.DataFrame([summarize(k, outcomes[k]) for k in order])
    ref = outcomes[best_fixed]["u"].values
    cis = []
    for k in order:
        cis.append(cluster_boot(outcomes[k]["u"].values - ref, rep["source"].values, rng))
    table["diff_vs_best_fixed"] = [c[0] for c in cis]
    table["ci_lo"], table["ci_hi"] = [c[1] for c in cis], [c[2] for c in cis]
    # The primary research question: does age add beyond complexity + rate?
    R["age_adds_beyond_rate"] = cluster_boot(
        outcomes["age_aware_tree"]["u"].values - outcomes["rate_tree"]["u"].values,
        rep["source"].values, rng)
    R["tree_vs_heuristic"] = cluster_boot(
        outcomes["age_aware_tree"]["u"].values - outcomes["timing_heuristic"]["u"].values,
        rep["source"].values, rng)
    R["tree_vs_interrupt"] = cluster_boot(
        outcomes["age_aware_tree"]["u"].values - outcomes["interrupt_deadline"]["u"].values,
        rep["source"].values, rng)
    table.to_csv(out / "policy_table.csv", index=False)
    R["policy_table"] = table.round(4).to_dict("records")

    # ---- Noisy update-rate sensitivity (frozen tree, rate input misreported)
    m, cols, hp = trees["age_aware_tree"]
    noisy = []
    for _ in range(50):
        f = np.exp(rng.normal(0, 0.5, len(rep)))       # x0.6..x1.6 typical error
        X = rep[cols].copy()
        X["update_rate"] *= f
        X["exp_delib_delay"] *= f
        X["exp_age_at_exec"] = X["age_turns"] + X["exp_delib_delay"]
        noisy.append(apply_choice(rep, m.predict(X) > hp["margin"])["u"].mean())
    R["noisy_rate_utility"] = dict(mean=float(np.mean(noisy)), sd=float(np.std(noisy)),
                                   clean=float(outcomes["age_aware_tree"]["u"].mean()))

    # ---- Timing controls, per condition
    cond = rep.groupby(["rate", "age"]).agg(
        fast=("u_fast", "mean"), deliberate=("u_deliberate", "mean"),
        fast_plus_delay=("u_fast_plus_delay", "mean"),
        delib_delay=("delay_deliberate", "mean"),
        stale_fast=("stale_fast", "mean"), stale_deliberate=("stale_deliberate", "mean"),
        coll_fast=("coll_fast", "mean"), coll_deliberate=("coll_deliberate", "mean"),
        n=("u_fast", "size")).reset_index()
    cond["quality_effect"] = cond["deliberate"] - cond["fast_plus_delay"]   # same timing
    cond["delay_cost"] = cond["fast"] - cond["fast_plus_delay"]             # same answer
    cond.to_csv(out / "conditions.csv", index=False)
    R["conditions"] = cond.round(4).to_dict("records")
    by_diff = rep.groupby(["difficulty", "rate", "age"])["gain"].mean().reset_index()
    by_diff.to_csv(out / "gain_by_difficulty.csv", index=False)

    # ---- Repeat-call variability
    calls = [json.loads(l) for l in open(Path(args.data) / "calls.jsonl")]
    rep_pairs = {}
    for c in calls:
        rep_pairs.setdefault((c["id"], c["mode"]), {})[c["rep"]] = c["executed_action"]
    agree = {m: [v[0] == v[1] for (i, mm), v in rep_pairs.items() if mm == m and len(v) == 2]
             for m in ("fast", "deliberate")}
    R["repeat_agreement"] = {m: (float(np.mean(a)) if a else None, len(a)) for m, a in agree.items()}
    R["fallback_rate"] = {m: float(np.mean([c["fallback"] for c in calls if c["mode"] == m]))
                          for m in ("fast", "deliberate")}
    toks = [c.get("completion_tokens") or 0 for c in calls if c["mode"] == "deliberate"]
    R["delib_tokens"] = dict(median=float(np.median(toks)), p90=float(np.percentile(toks, 90)))
    lat = {m: [c.get("latency_s") or 0 for c in calls if c["mode"] == m] for m in ("fast", "deliberate")}
    R["latency_s_median"] = {m: float(np.median(v)) for m, v in lat.items()}
    R["trees"] = {k: dict(hp=v[2], text=export_text(v[0], feature_names=v[1]))
                  for k, v in trees.items()}
    (out / "tree_age_aware.txt").write_text(R["trees"]["age_aware_tree"]["text"])
    (out / "summary.json").write_text(json.dumps(R, indent=1, default=float))

    figures(out, rep, table, cond, by_diff, trees, synthetic)
    print(json.dumps({k: R[k] for k in ("synthetic_data", "best_fixed_on_val", "paused_control",
                                        "age_adds_beyond_rate", "tree_vs_heuristic",
                                        "tree_vs_interrupt")}, indent=1, default=float))
    print(table.round(3).to_string(index=False))


# ------------------------------------------------------------------ figures
def style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRAY)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)


def stamp(fig, synthetic):
    if synthetic:
        fig.text(0.99, 0.01, "SYNTHETIC PIPELINE TEST — NOT RESULTS", ha="right",
                 color=RED, fontsize=9, weight="bold")


def figures(out, rep, table, cond, by_diff, trees, synthetic):
    rate_labels = [f"{RATE_NAMES[r]}\n({r} tok/turn)" for r in RATES]

    # 1. Where does deliberate pay off? Advantage by update rate, age, difficulty.
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    width, x = 0.2, np.arange(len(RATES))
    series = [("E", 0, BLUE), ("E", 2, AQUA), ("H", 0, ORANGE), ("H", 2, MAGENTA)]
    for i, (d, a, col) in enumerate(series):
        vals = [by_diff[(by_diff.difficulty == d) & (by_diff.rate == r) & (by_diff.age == a)]
                ["gain"].mean() for r in RATES]
        ax.bar(x + (i - 1.5) * width, vals, width - 0.02, color=col,
               label=f"{'Easy' if d == 'E' else 'Hard'}, age {a}")
    ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xticks(x, rate_labels)
    style(ax, "Deliberate minus fast (lanes at fixed horizon)", "World update rate",
          "Mean utility gain")
    ax.legend(frameon=False, fontsize=9, ncol=2)
    stamp(fig, synthetic)
    fig.tight_layout()
    fig.savefig(out / "fig1_gain_by_condition.png", dpi=200)
    plt.close(fig)

    # 2. Policy comparison with paired cluster-bootstrap CIs.
    show = ["always_fast", "always_deliberate", "difficulty_tree", "timing_heuristic",
            "rate_tree", "age_aware_tree", "random_matched", "interrupt_deadline"]
    t = table.set_index("policy").loc[show]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    cols = [GRAY, GRAY, BLUE, YELLOW, AQUA, ORANGE, GRAY, VIOLET]
    y = np.arange(len(show))[::-1]
    ax.barh(y, t["diff_vs_best_fixed"], color=cols, height=0.6)
    ax.errorbar(t["diff_vs_best_fixed"], y,
                xerr=[t["diff_vs_best_fixed"] - t["ci_lo"], t["ci_hi"] - t["diff_vs_best_fixed"]],
                fmt="none", ecolor=INK, capsize=3, linewidth=1)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(y, [s.replace("_", " ") for s in show])
    style(ax, "Held-out utility vs. best fixed policy (95% cluster CI)",
          "Δ utility (lanes)")
    ax.grid(axis="x", color="#ececec")
    stamp(fig, synthetic)
    fig.tight_layout()
    fig.savefig(out / "fig2_policies.png", dpi=200)
    plt.close(fig)

    # 3. Timing controls: quality effect vs delay cost.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, a in zip(axes, AGES):
        c = cond[cond.age == a].set_index("rate").loc[list(RATES)]
        ax.bar(x - 0.2, c["quality_effect"], 0.38, color=BLUE, label="Better answer (same timing)")
        ax.bar(x + 0.2, -c["delay_cost"], 0.38, color=ORANGE, label="Cost of acting later (same answer)")
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_xticks(x, [RATE_NAMES[r] for r in RATES])
        style(ax, f"Observation age {a}", "World update rate",
              "Lanes" if a == 0 else None)
    axes[0].legend(frameon=False, fontsize=8)
    stamp(fig, synthetic)
    fig.tight_layout()
    fig.savefig(out / "fig3_timing_controls.png", dpi=200)
    plt.close(fig)

    # 4. Stale-action rate.
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for j, (a, ls) in enumerate(((0, "-"), (2, "--"))):
        c = cond[cond.age == a].set_index("rate").loc[list(RATES)]
        ax.plot(x, c["stale_deliberate"] * 100, ls, marker="o", color=ORANGE, lw=2,
                label=f"deliberate, age {a}")
        ax.plot(x, c["stale_fast"] * 100, ls, marker="o", color=BLUE, lw=2,
                label=f"fast, age {a}")
    ax.set_xticks(x, [RATE_NAMES[r] for r in RATES])
    style(ax, "Stale actions: safe when observed, a collision when executed",
          "World update rate", "% of decisions")
    ax.legend(frameon=False, fontsize=8)
    stamp(fig, synthetic)
    fig.tight_layout()
    fig.savefig(out / "fig4_stale_actions.png", dpi=200)
    plt.close(fig)

    # 5. Interruption curve (TA question): utility vs tokens kept, per rate.
    fig, ax = plt.subplots(figsize=(7, 3.8))
    names = ["fast"] + [f"cut{c}" for c in INTERRUPT_CUTS] + ["deliberate"]
    xs = np.arange(len(names))
    for r, col in zip(RATES, (BLUE, AQUA, ORANGE)):
        sub = rep[rep.rate == r]
        ax.plot(xs, [sub[f"u_{n}"].mean() for n in names], marker="o", color=col, lw=2,
                label=RATE_NAMES[r])
    ax.set_xticks(xs, ["0\n(fast)"] + [str(c) for c in INTERRUPT_CUTS] + ["full"])
    style(ax, "Stop thinking after k tokens, then answer", "Reasoning tokens kept",
          "Mean utility")
    ax.legend(frameon=False, fontsize=9, title="update rate", title_fontsize=9)
    stamp(fig, synthetic)
    fig.tight_layout()
    fig.savefig(out / "fig5_interrupt_curve.png", dpi=200)
    plt.close(fig)

    # 6. The frozen tree.
    m, cols, _ = trees["age_aware_tree"]
    fig, ax = plt.subplots(figsize=(11, 5))
    plot_tree(m, feature_names=cols, filled=False, impurity=False, rounded=True, ax=ax,
              fontsize=8, precision=2)
    stamp(fig, synthetic)
    fig.savefig(out / "fig6_tree.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
