"""Pure interface. Gate has no authority over quantity, forced exits or fills."""

import math


def score(mode, tf, vol, side):
    if mode in ("confidence", "joint"):
        s = abs(tf["p_up"] - tf["p_down"]) / tf["signal_scale"]
    if mode == "none":
        return 1.0
    if mode == "confidence":
        return s * (1 - tf["p_flat"]) * max(0, side * tf["mu_bps"])
    if mode in ("sigma", "band"):
        return vol["sigma_clock_bps"]
    if mode == "joint":
        return s * vol["sigma_clock_bps"]
    if mode == "side":
        return vol["p_long" if side > 0 else "p_short"]
    if mode == "move":
        return vol["p_move_gt_cost"]
    if mode == "er":
        return vol["efficiency_pred"] * vol["p_move_gt_cost"]
    raise ValueError(mode)


def decide(tf, vol, intent, cfg):
    mode = cfg["mode"]
    action = intent["action"]

    def result(ok, reason):
        return dict(
            event_id=tf["event_id"],
            allow_new_risk=bool(ok),
            mode=mode,
            threshold_version=cfg.get("version", "v1"),
            reason=reason,
            close_old=action in ("CLOSE", "FLAT")
            or (
                action == "REVERSE"
                and (
                    bool(ok)
                    or cfg.get("reverse", "close") == "close"
                    or intent.get("risk_forced", False)
                )
            ),
        )

    if intent.get("event_id", tf["event_id"]) != tf["event_id"]:
        raise ValueError("intent ID")
    if action in ("HOLD", "CLOSE", "REDUCE", "FLAT") or intent.get("risk_forced"):
        return result(False, "PRESERVE_ACTION")
    if action not in ("OPEN_LONG", "OPEN_SHORT", "REVERSE", "INCREASE"):
        raise ValueError(action)
    if cfg.get("scope") == "reverse_only" and action != "REVERSE":
        return result(True, "OUT_OF_SCOPE")
    if not tf["ready"]:
        return result(False, "TF_NOT_READY")
    if mode not in ("none", "confidence"):
        if vol is not None:
            for k in (
                "event_id",
                "H_seconds",
                "fold_id",
                "instrument",
                "decision_ts_ns",
            ):
                if tf[k] != vol[k]:
                    raise ValueError("snapshot mismatch " + k)
            if vol["cost_model_id"] != tf["cost_model_id"]:
                raise ValueError("cost mismatch")
        if not vol or not vol["ready"] or vol["available_ts_ns"] > tf["decision_ts_ns"]:
            return result(cfg.get("fallback") == "baseline", "UNAVAILABLE")
    x = score(mode, tf, vol, intent["desired_side"])
    if not math.isfinite(x):
        return result(cfg.get("fallback") == "baseline", "UNAVAILABLE")
    ok = cfg.get("lo", -math.inf) <= x <= cfg.get("hi", math.inf)
    return result(ok, "PASS" if ok else "VETO")


def target(q, proposal, decision):
    if q * proposal < 0 and not decision["allow_new_risk"]:
        return 0 if decision["close_old"] else q
    if abs(proposal) > abs(q) and not decision["allow_new_risk"]:
        return q
    return proposal
