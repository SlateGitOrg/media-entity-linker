"""NIL-aware evaluation: accuracy on clients next to the false-attribution rate."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .dataset import GoldMention, Split
from .pipeline import Linker


@dataclass(frozen=True, slots=True)
class SystemMetrics:
    in_kb_accuracy: float
    nil_precision: float | None
    nil_recall: float | None
    false_attribution_rate: float
    ambiguous_accuracy: float | None
    hard_accuracy: float | None
    non_client_correct: float | None


@dataclass(frozen=True, slots=True)
class Evaluation:
    split: str
    tau: float
    n_mentions: int
    n_in_kb: int
    n_ambiguous: int
    n_hard: int
    n_non_client: int
    detection_recall: float
    candidate_recall: float
    prior: SystemMetrics
    full: SystemMetrics
    alert_precision: float
    alert_recall: float


Prediction = tuple[GoldMention, str | None]


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def system_metrics(predictions: Sequence[Prediction]) -> SystemMetrics:
    in_kb = [(g, p) for g, p in predictions if g.entity is not None]
    non_client = [(g, p) for g, p in predictions if g.entity is None]
    predicted_nil = [(g, p) for g, p in predictions if p is None]
    nil_hits = sum(1 for g, p in predicted_nil if g.entity is None)
    ambiguous = [(g, p) for g, p in in_kb if g.ambiguous]
    hard = [(g, p) for g, p in in_kb if g.hard]
    return SystemMetrics(
        in_kb_accuracy=sum(1 for g, p in in_kb if p == g.entity) / max(len(in_kb), 1),
        nil_precision=_ratio(nil_hits, len(predicted_nil)),
        nil_recall=_ratio(nil_hits, len(non_client)),
        false_attribution_rate=sum(1 for _, p in non_client if p is not None)
        / max(len(non_client), 1),
        ambiguous_accuracy=_ratio(sum(1 for g, p in ambiguous if p == g.entity), len(ambiguous)),
        hard_accuracy=_ratio(sum(1 for g, p in hard if p == g.entity), len(hard)),
        non_client_correct=_ratio(sum(1 for _, p in non_client if p is None), len(non_client)),
    )


def _alert_pairs(alerts) -> set[tuple[str, str, str]]:
    return {(a.article_id, a.company_id, a.category) for a in alerts}


def evaluate(linker: Linker, split: Split, tau: float | None = None) -> Evaluation:
    tau = linker.tau if tau is None else tau
    prior_preds: list[Prediction] = []
    full_preds: list[Prediction] = []
    detected = 0
    in_kb_total = 0
    in_candidates = 0
    gold_alerts: set[tuple[str, str, str]] = set()
    pred_alerts: set[tuple[str, str, str]] = set()
    for article in split.articles:
        analysis = linker.analyse(article.text)
        for gold in article.mentions:
            i = analysis.index_of(gold.start, gold.end)
            detected += i is not None
            if gold.entity is not None:
                in_kb_total += 1
                if i is not None and any(
                    c.company_id == gold.entity for c in analysis.candidates[i]
                ):
                    in_candidates += 1
            prior_preds.append((gold, None if i is None else linker.prior_choice(analysis, i)))
            full_preds.append((gold, None if i is None else linker.model_choice(analysis, i, tau)))
        gold_alerts |= {(article.id, a.entity, a.category) for a in article.adverse}
        pred_alerts |= _alert_pairs(linker.screen(article.id, article.text, tau))
    hits = len(gold_alerts & pred_alerts)
    in_kb = [g for g, _ in full_preds if g.entity is not None]
    return Evaluation(
        split=split.name,
        tau=tau,
        n_mentions=len(full_preds),
        n_in_kb=len(in_kb),
        n_ambiguous=sum(1 for g in in_kb if g.ambiguous),
        n_hard=sum(1 for g in in_kb if g.hard),
        n_non_client=len(full_preds) - len(in_kb),
        detection_recall=detected / max(len(full_preds), 1),
        candidate_recall=in_candidates / max(in_kb_total, 1),
        prior=system_metrics(prior_preds),
        full=system_metrics(full_preds),
        alert_precision=hits / len(pred_alerts) if pred_alerts else 1.0,
        alert_recall=hits / len(gold_alerts) if gold_alerts else 1.0,
    )


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_report(ev: Evaluation) -> str:
    """Plain-text report: the headline table, the by-subset table and the pipeline stages."""
    rows: list[tuple[str, SystemMetrics]] = [("prior-only", ev.prior), ("full model", ev.full)]
    head = ["system", "in-KB acc", "NIL prec", "NIL recall", "false attr.", "hard acc"]
    lines = [
        f"split: {ev.split}  mentions: {ev.n_mentions}  tau: {ev.tau:.4f}",
        "",
        _row(head, HEAD_WIDTHS),
    ]
    for name, m in rows:
        lines.append(
            _row(
                [
                    name,
                    _fmt(m.in_kb_accuracy),
                    _fmt(m.nil_precision),
                    _fmt(m.nil_recall),
                    _fmt(m.false_attribution_rate),
                    _fmt(m.hard_accuracy),
                ],
                HEAD_WIDTHS,
            )
        )
    subsets: list[tuple[str, int, Callable[[SystemMetrics], float | None]]] = [
        ("in-KB mentions", ev.n_in_kb, lambda m: m.in_kb_accuracy),
        ("ambiguous alias", ev.n_ambiguous, lambda m: m.ambiguous_accuracy),
        ("hard ambiguous", ev.n_hard, lambda m: m.hard_accuracy),
        ("non-client (NIL ok)", ev.n_non_client, lambda m: m.non_client_correct),
    ]
    lines += ["", _row(["subset", "n", "prior-only", "full model"], SUBSET_WIDTHS)]
    for name, n, get in subsets:
        lines.append(_row([name, str(n), _fmt(get(ev.prior)), _fmt(get(ev.full))], SUBSET_WIDTHS))
    lines += [
        "",
        f"mention detection recall: {ev.detection_recall:.3f}",
        f"candidate recall@10 (in-KB): {ev.candidate_recall:.3f}",
        f"alerts: precision {ev.alert_precision:.3f}  recall {ev.alert_recall:.3f}",
    ]
    return "\n".join(lines)


HEAD_WIDTHS = (14, 11, 10, 12, 13, 10)
SUBSET_WIDTHS = (22, 6, 12, 12)


def _row(cells: Sequence[str], widths: Sequence[int]) -> str:
    out = [
        cell.ljust(w) if i == 0 else cell.rjust(w)
        for i, (cell, w) in enumerate(zip(cells, widths, strict=True))
    ]
    return "".join(out).rstrip()
