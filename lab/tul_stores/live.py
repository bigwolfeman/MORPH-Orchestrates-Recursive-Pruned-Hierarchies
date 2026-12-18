"""Render the local TUL wave status using existing artifacts only."""

import argparse
from datetime import datetime
from html import escape
import json
from pathlib import Path
import re
import tempfile
import time
from zoneinfo import ZoneInfo

from omegaconf import OmegaConf


CHICAGO = ZoneInfo("America/Chicago")
CUTOFF = datetime(2026, 12, 18, 15, 30, tzinfo=CHICAGO)
ARTIFACTS = (
    Path(__file__).resolve().parents[2]
    / "ignored/experiment-artifacts/2026-12-17-tul-context-and-storage"
)
ACTIONS = ("train", "quality", "timing")
HOLD_STATES = {"pause", "waiting", "stopped-idle"}
HOST_RECORD = re.compile(r"^([0-9.]+) ([0-9.]+) \[[\d, ]*\] ([\w-]+)")


def local_time(timestamp):
    return datetime.fromtimestamp(timestamp, CHICAGO).strftime("%b %d, %H:%M:%S %Z")


def tail(path, size=16384):
    """Read complete records from a small bounded tail of an append-only log."""
    try:
        with path.open("rb") as stream:
            offset = max(0, stream.seek(0, 2) - size)
            stream.seek(offset)
            data = stream.read(size)
    except FileNotFoundError:
        return []
    lines = data.split(b"\n")
    return [line.decode(errors="replace") for line in lines[bool(offset):-1]]


def read_json(path):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        # The guard creates its status file before writing the JSON record.
        if path.suffix == ".status":
            return None
        raise


def latest_metrics(path):
    lines = tail(path)
    return json.loads(lines[-1]) if lines else {}


def host_snapshot(path):
    lines = tail(path)
    if not lines:
        return "", ""
    match = HOST_RECORD.match(lines[-1])
    if not match:
        return "Unrecognized guard record", ""
    stamp, _, state = match.groups()
    return state, f"{local_time(float(stamp))} · {lines[-1]}"


def read_attempt(root, tag, cfg):
    guard = root / "guard"
    run = root / tag
    status = read_json(guard / (tag + ".status")) or {}
    summary = (read_json(run / "summary.json") or {}) if status.get("completed") else {}
    state, snapshot = host_snapshot(guard / (tag + ".host"))
    done = (
        status.get("completed") is True and status.get("exit_code") == 0
        and summary.get("complete") is True and bool(summary.get("wandb"))
        and status.get("wandb") == summary["wandb"]
        and summary.get("trained_steps") == cfg.training.steps
        and summary.get("data_sha") == cfg.stream_sha
    )
    if done:
        label = "Completed"
    elif status.get("exit_code") in (143, 124):
        label = f"Interrupted (exit {status['exit_code']})"
    elif status:
        label = f"Incomplete (exit {status.get('exit_code', 'unknown')})"
    elif (guard / (tag + ".exit")).exists():
        label = "Worker exited. Awaiting guard verdict."
    elif state in HOLD_STATES:
        label = "UPS protection hold at last sample"
    elif state in {"hard-stop", "other-gpu"}:
        label = f"Guard stop at last sample ({state})"
    elif state in {"active", "continue"}:
        label = "Active at last guard sample"
    else:
        label = "Awaiting guard sample"
    return done, label, snapshot, summary


def quality_rows(arms, keys, cfg):
    rows = []
    for key in keys:
        result = arms.get(key)
        if result is None:
            continue
        edited = [
            result[family][f"edited{phase}"]
            for family in cfg.families for phase in (2, 6)
        ]
        correct = sum(group["correct"] for group in edited)
        targets = sum(group["targets"] for group in edited)
        label = "All-active TUL" if key == "all_active" else cfg.variants[key].name
        rows.append(
            f"<li>{escape(label)} · Web CE {result['web']:.4f} · "
            f"Edited accuracy {result['edited_accuracy']:.1%} "
            f"({correct:,}/{targets:,} answers pooled) · "
            f"Clean accuracy {result['clean_accuracy']:.1%}</li>"
        )
    return "<ul>" + "".join(rows) + "</ul>" if rows else ""


def pair_card(root, pair, keys, cfg, entries, aggregate):
    variants = " + ".join(cfg.variants[key].name for key in keys)
    sections = []
    finished = 0
    for action in ACTIONS:
        prefix = f"{pair}-{action}"
        pattern = re.compile(re.escape(prefix) + r"(\d+)?$")
        tags = sorted(
            (name for name in entries if pattern.fullmatch(name)),
            key=lambda name: int(pattern.fullmatch(name)[1] or 1),
        )
        done, label, snapshot, summary = False, "Awaiting attempt", "", {}
        worker = ""
        history = [(tag, read_attempt(root, tag, cfg)) for tag in tags]
        if history:
            worker, result = next((item for item in history if item[1][0]), history[-1])
            done, label, snapshot, summary = result
        finished += done
        extra = ""
        if action == "train":
            total = cfg.training.steps
            previous = [
                int(marker.name.removeprefix("step").removesuffix(".digest.json"))
                for tag in tags for marker in (root / tag).glob("step*.digest.json")
                if marker.with_name(marker.name.replace(".digest.json", ".pt")).is_file()
            ]
            if previous:
                extra += f"<p>Latest recorded checkpoint marker · {max(previous):,}</p>"
            row = latest_metrics(root / worker / "metrics.jsonl") if worker else {}
            if done:
                extra += f"<p>{total:,} / {total:,} steps · {summary['scored_per_arm']:,} scored tokens per arm</p>"
            elif row:
                extra += (
                    f"<p>{row['step']:,} / {total:,} steps logged on this attempt</p>"
                    f"<progress value='{row['step']}' max='{total}' "
                    f"aria-label='{escape(pair)} training steps'></progress>"
                )
            else:
                extra += f"<p>Awaiting first logged step of {total:,}</p>"
            if row:
                losses = " · ".join(
                    f"{escape(cfg.variants[key].name)} CE {row[key + '/ce']:.4f}" for key in keys
                )
                extra += f"<p>Latest training metrics · {losses} · {row['pair_tps']:,.0f} pair tokens/s</p>"
        elif action == "quality" and done:
            extra = quality_rows(summary.get("arms", {}), [*keys, "all_active"], cfg)
        elif action == "timing" and done:
            raw = summary.get("unfiltered", {})
            timing = aggregate.get("timings", {}).get(pair, {})
            if raw:
                extra += (
                    f"<p>Unfiltered · {raw['requests']:,} requests across "
                    f"{raw['total_sets']:,} matched sets</p>"
                )
            if timing:
                extra += (
                    f"<p>UPS-filtered · {timing['kept_sets']:,}/{timing['total_sets']:,} "
                    "matched sets retained</p>"
                )
                values = timing.get("post_prefill_tokens_per_s", {})
                for key in keys:
                    if key in values:
                        extra += (
                            f"<p>{escape(cfg.variants[key].name)} · "
                            f"{values[key]:,.1f} post-prefill tokens/s</p>"
                        )
        badge = "hold" if "hold" in label or "Interrupted" in label else ""
        details = f"<p>{escape(worker)} · {len(tags)} attempt(s)</p>" if worker else ""
        if snapshot:
            details += f"<details><summary>Latest host log sample</summary><pre>{escape(snapshot)}</pre></details>"
        earlier = [f"{tag} · {status}" + (f" · {record}" if record else "")
                   for tag, (_, status, record, _) in history if tag != worker]
        if earlier:
            prior = escape("\n".join(earlier))
            details += f"<details><summary>Other attempts</summary><pre>{prior}</pre></details>"
        sections.append(
            f"<section><h3>{'Training' if action == 'train' else action.title()}</h3>"
            f"<p class='status {badge}'>{escape(label)}</p>{details}{extra}</section>"
        )
    return f"<article><h2>{escape(pair.title())}</h2><p>{escape(variants)}</p>{''.join(sections)}</article>", finished


def additional(root):
    """Use completion markers from the follow-up studies, never estimates."""
    folder = root.parent / "2026-12-18-tul-deferred-publication"
    config = OmegaConf.load(Path(__file__).resolve().parents[1]/"tul_deferred/deferred.yaml")
    entries = {path.name.partition(".")[0] for path in (folder/"guard").glob("*")}
    measured = read_json(folder/"aggregate.json") or {}
    timing = {"timings":{"deferred":measured.get("timing",{})}}
    pair = pair_card(folder,"deferred",config.pairs.deferred,config,entries,timing)
    parts = []
    finished = 0
    for title, slug, key in [
        ("History or question?", "2026-12-18-tul-history-or-question", "location-evaluation"),
        ("Live graphs vs Flat14", "2026-12-18-tul-graph-versus-autoregressive", "sampled-graph"),
    ]:
        folder = root.parent / slug
        logs = list((folder/"guard").glob(key+"*.host"))
        info = "Waiting for preceding jobs"
        if logs:
            sample = max(logs,key=lambda p:p.stat().st_mtime)
            status = read_json(sample.with_suffix(".status")) or {}
            state, text = host_snapshot(sample)
            info = ("UPS protection hold" if state in HOLD_STATES else "Latest guard sample")+" · "+escape(text)
            if status.get("completed"):
                output = read_json(folder / sample.stem / "summary.json")
                if not output or output["wandb"]!=status["wandb"] or not output["complete"]:
                    raise ValueError("invalid follow-up completion")
                finished += 1
                info = "Completed · "+escape(output["wandb"])
            elif status:
                info = "Incomplete · worker exit "+str(status["exit_code"])
        parts.append(f"<section><h3>{title}</h3><p>{info}</p></section>")
    return [pair, ("<article><h2>Follow-up measurements</h2>"+''.join(parts)+"</article>",finished)]


def learning_card(root):
    folder = root.parent / "2026-12-18-tul-longer-grouping"
    logs = sorted((folder / "guard").glob("grouping-train*.host"), key=lambda p: p.stat().st_mtime)
    state = "Waiting for the graph measurement"
    completed = 0
    curve = {}
    progress = ""
    for log in logs:
        job = folder / log.stem
        state, text = host_snapshot(log)
        state = "UPS protection hold" if state in HOLD_STATES else "Latest guard sample · " + escape(text)
        rows = tail(job / "metrics.jsonl")
        if rows:
            step = json.loads(rows[-1])["total"]
            progress = f'<progress value="{step - 3000}" max="9000"></progress><p>{step:,} / 12,000 updates</p>'
        for stage in sorted(job.glob("at*/summary.json")):
            record = read_json(stage)
            if record["complete"]:
                curve[3000] = record["baseline"]
                curve[record["total_steps"]] = record
        status = read_json(log.with_suffix(".status"))
        if status and status["completed"]:
            result = read_json(job / "summary.json")
            if not (result and result["complete"] and result["total_steps"] == 12000 and
                    result["wandb"] == status["wandb"] and 12000 in curve):
                raise ValueError("missing final grouping evidence")
            completed = 1
            state = "Completed · " + escape(result["wandb"])
        elif status:
            state = "Incomplete · worker exit " + str(status["exit_code"])
    details = []
    for step, record in sorted(curve.items()):
        a, b = (record["arms"][name] for name in ["contextual", "token_hnet"])
        rate = record["splits"]["token_hnet"]["web"]["four_rate"]
        details.append(f"<section><h3>{step:,} updates</h3>"
                       f"<p>Edited answers · {a['edited_accuracy']:.2%} vs {b['edited_accuracy']:.2%}<br>"
                       f"Web loss · {a['web']:.4f} vs {b['web']:.4f}<br>"
                       f"Learned policy chose four · {rate:.2%}</p></section>")
    return (f"<article><h2>Longer grouping</h2><p>{state}</p>{progress}"
            f"<p>Contextual TUL vs Token H-Net TUL</p>{''.join(details)}</article>", completed)


def render(root, cfg, refresh):
    now = datetime.now(CHICAGO)
    queue_lines = tail(root / "queue.log")
    # The queue forwards child stdout, so only known queue lifecycle records
    # enter the page. Host samples contain load telemetry only.
    complete_message = "All requested pairs and measurements complete"
    event_pattern = re.compile(
        r"^([\dT:+-]+) ([a-z_]+-(?:train|quality|timing)\d*) "
        r"(complete W&B [\w-]+|interrupted, preserving outputs\. "
        r"Recheck for a quiet host before resuming\.|no worker started, waiting for the guard)$"
    )
    queue_events = [line for line in queue_lines if event_pattern.fullmatch(line)]
    queue_done = any(
        line.endswith(" " + complete_message)
        and re.fullmatch(r"[\dT:+-]+", line.split(" ", 1)[0])
        for line in queue_lines
    )
    if queue_done:
        queue_events.append("Storage wave completed")
    entries = {path.name for path in root.iterdir() if path.is_dir()}
    entries.update(path.name.partition(".")[0] for path in (root / "guard").iterdir())
    aggregate = read_json(root / "aggregate.json") or {}
    cards = [pair_card(root, pair, keys, cfg, entries, aggregate) for pair, keys in cfg.pairs.items()]
    total = len(cards) * len(ACTIONS) + 6
    cards.extend(additional(root))
    cards.insert(0, learning_card(root))
    successful = sum(count for _, count in cards)
    stopped = (root / "STOP").exists()
    cutoff = now >= CUTOFF
    final = (queue_done and successful == total) or cutoff
    if queue_done and successful == total:
        state = "Queue completed"
    elif cutoff:
        state = "Hard cutoff reached. Queue completion unconfirmed."
    elif stopped:
        state = "Operator stop marker present"
    elif queue_done:
        state = "Storage wave complete. Follow-up measurements pending."
    else:
        state = "Queue completion pending"
    queue = escape("\n".join(queue_events[-8:])) or "Awaiting queue lifecycle records"
    verdict = aggregate.get("primary", {}).get("verdict")
    primary = f"<p>Storage comparison · {escape(verdict)}</p>" if verdict else ""
    cap = "" if final else f'<meta http-equiv="refresh" content="{refresh}">'
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{cap}<title>TUL wave live status</title>
<style>
* {{ box-sizing: border-box }}
body {{ font: 1rem/1.55 system-ui, sans-serif; background: #f1f5fa; color: #182736;
       margin: 0 auto; max-width: 74rem; padding: 1rem; }}
h1, h2, h3, p {{ margin: 0 0 .6rem; }}
main {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 23rem), 1fr)); gap: 1rem; }}
article, aside {{ background: #fff; border: 1px solid #becddb; border-radius: .6rem; padding: 1rem; }}
aside {{ margin-bottom: 1rem; }}
section {{ border-top: 1px solid #d7e1ea; margin-top: .85rem; padding-top: .75rem; }}
.status {{ color: #134d83; font-weight: 700; }}
.hold {{ color: #8c3a00; }}
details {{ margin: .5rem 0; }}
pre {{ white-space: pre-wrap; overflow-wrap: anywhere; margin: .5rem 0; }}
progress {{ width: 100%; accent-color: #287bb9; }}
</style></head><body>
<h1>TUL wave live status</h1><p><a href="samples.html">Compare available text samples</a></p><aside aria-label="Queue status">
<p class="status">{state} · {successful}/{total} jobs with matching completion records</p>
<p>Snapshot · {local_time(now.timestamp())} · hard cutoff · {local_time(CUTOFF.timestamp())} · America/Chicago</p>
{primary}
<details open><summary>Recent queue events</summary><pre>{queue}</pre></details>
</aside><main>{''.join(card for card, _ in cards)}</main>
</body></html>"""
    return page, final


def write_page(root, page):
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=root, prefix=".live-", delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(page)
        temporary.replace(root / "live.html")
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Refresh until completion or cutoff")
    parser.add_argument("--interval", type=int, default=60, help="Refresh interval in seconds")
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be positive")
    cfg = OmegaConf.load(Path(__file__).with_name("wave.yaml"))
    while True:
        page, final = render(ARTIFACTS, cfg, args.interval)
        write_page(ARTIFACTS, page)
        if final or not args.watch:
            break
        remaining = (CUTOFF - datetime.now(CHICAGO)).total_seconds()
        time.sleep(min(args.interval, max(remaining, 0)))


if __name__ == "__main__":
    main()
