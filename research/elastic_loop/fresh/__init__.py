"""Fresh probes at test time (research/elastic_loop/PLAN-cluster-only.md Section 8, revised after
``reviews/astra-critique-plan-fresh-probes.md``): NON-sealed, exploratory items generated at test time, with zero
outgoing edges in the decision graph.

  generators  the pinned recipes and the three gradeable generators (procedural set B, IFEval-style, templated
              arithmetic), the CPU recipe checks and the probe-B format twins
  freshness   the stage plans, atomic per-stage seed reservation, deterministic family streams, the read-only
              build-pinned screen (accept / reject only) and the accepted manifest written before inference
  reports     Probe A's registered alarms and IFEval cap analysis, the pinned repetition detector, the IFEval prefix
              replay, the sealed-until-dev-decision report, and Probe B's routed-behaviour report
  probe       the entry points the cluster runtime calls (prepare / evaluator arguments / reports) and a CLI

Nothing here reads or writes a registered marker, bank, fit, release or sealed split: every output lives under
``<root>/probes/<stage>/`` (:func:`fresh.probe.probe_paths`).
"""
