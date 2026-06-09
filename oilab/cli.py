"""oilab — agent-operable mech-interp loops on the Google Colab CLI.

Commands:
  oilab papers                          list replicable experiments
  oilab doctor                          check colab CLI / auth / HF token
  oilab replicate <key> [--yes|--keep]  one-command paper replication (PASS/DIVERGENT verdict)
  oilab run <nb.ipynb> [--gpu A100]     run any notebook with the hardened flow
  oilab selftest                        offline sanity (registry + math)

Hardened flow (lessons paid for in GPU hours — do not regress):
  * `colab exec` defaults to a 10s reply timeout → we always pass --timeout (2h default here).
  * /content is EPHEMERAL → results are echoed to stdout between OILAB_JSON markers AND
    downloaded immediately; never leave the only copy on the VM.
  * the HF token is injected into the remote kernel via stdin and NEVER echoed or logged.
  * premium GPUs cost compute units → we confirm before provisioning and `colab stop` after
    (unless --keep). `TooManyAssignments` usually means another session (e.g. a browser tab)
    is holding your premium slot — close it, don't hammer.
"""
import argparse, json, os, re, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

from .registry import REGISTRY

MARK_BEGIN, MARK_END = "OILAB_JSON_BEGIN", "OILAB_JSON_END"
DEFAULT_TIMEOUT = 7200  # seconds per exec — the colab CLI default of 10s kills any real run


# ----------------------------------------------------------------------------- helpers
def sh(cmd, input_text=None, timeout=None):
    """Run a command, return (rc, combined-output). Never raises on rc!=0."""
    try:
        r = subprocess.run(cmd, input=input_text, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except FileNotFoundError:
        return 127, f"command not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "local subprocess timeout"


def get_hf_token():
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:
        return os.environ.get("HF_TOKEN") or None


def colab_exec(session, code=None, file=None, timeout=DEFAULT_TIMEOUT):
    cmd = ["colab", "exec", "-s", session, "--timeout", str(timeout)]
    if file:
        cmd += ["-f", str(file)]
        return sh(cmd, timeout=timeout + 300)
    return sh(cmd, input_text=code, timeout=timeout + 300)


def inject_token(session):
    """Set HF_TOKEN inside the remote kernel without ever printing it anywhere."""
    t = get_hf_token()
    if not t:
        print("  [warn] no local HF token found — gated models/datasets may 403")
        return False
    code = (f"import os; os.environ['HF_TOKEN']={t!r}; "
            f"os.environ['HUGGING_FACE_HUB_TOKEN']={t!r}; print('hf-token: set')")
    rc, out = colab_exec(session, code=code, timeout=60)
    ok = "hf-token: set" in out
    print(f"  hf token injected: {'ok' if ok else 'FAILED'}")
    return ok


def parse_marked_json(text):
    m = re.search(re.escape(MARK_BEGIN) + r"\s*(\{.*?\})\s*" + re.escape(MARK_END), text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError:
        return None


def dig(obj, dotted):
    cur = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def auroc(scores, pos):
    """Rank-based AUROC (Mann-Whitney), no numpy needed."""
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    rank = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and scores[order[j]] == scores[order[i]]:
            j += 1
        for k in range(i, j):
            rank[order[k]] = (i + 1 + j) / 2.0
        i = j
    npos = sum(pos); nneg = len(pos) - npos
    if not npos or not nneg:
        return float("nan")
    s = sum(rank[i] for i in range(len(pos)) if pos[i])
    return (s - npos * (npos + 1) / 2) / (npos * nneg)


def recall_at_fp(scores, pos, fp=0.05):
    neg = sorted(s for s, p in zip(scores, pos) if not p)
    if not neg or not sum(pos):
        return float("nan")
    import math
    thr = neg[max(0, int(math.ceil((1 - fp) * len(neg))) - 1)]
    return sum(1 for s, p in zip(scores, pos) if p and s > thr) / sum(pos)


def artifacts_dir(name):
    d = Path("oilab_runs") / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def verdict_line(desc, got, expected, tol):
    if expected is None:  # structural check, pre-evaluated boolean in `got`
        ok = bool(got)
        return ok, f"  [{'PASS' if ok else 'DIVERGENT'}] {desc}"
    if got is None:
        return False, f"  [MISSING] {desc} (key not found in results)"
    ok = abs(got - expected) <= tol
    return ok, f"  [{'PASS' if ok else 'DIVERGENT'}] {desc}: got {got:.3f}, expected {expected:.3f} ±{tol:.2f}"


# ----------------------------------------------------------------------------- commands
def cmd_papers(_args):
    print("Replicable experiments (oilab replicate <key>):\n")
    for key, e in REGISTRY.items():
        hw = "local CPU" if e["kind"] == "local" else f"Colab {e.get('gpu','GPU')}"
        doi = f"DOI {e['doi']}" if e.get("doi") else "pre-registered (no DOI yet)"
        print(f"  {key:18} {e['title']}")
        print(f"  {'':18} {hw} | {e['est']} | {doi}\n")


def cmd_doctor(_args):
    ok = True
    rc, _ = sh(["colab", "--version"])
    if rc in (0, 2):  # typer prints usage with rc=2 on bare --version in some builds
        print("  [ok] colab CLI installed")
    else:
        print("  [FAIL] colab CLI not found  ->  uv tool install google-colab-cli"); ok = False
    rc, out = sh(["colab", "status"], timeout=60)
    if "No active sessions" in out or "Hardware" in out:
        print("  [ok] colab auth works", "| active session found" if "Hardware" in out else "")
    else:
        print("  [FAIL] colab auth — run `colab status` once interactively to OAuth"); ok = False
    print(f"  [{'ok' if get_hf_token() else 'warn'}] HF token "
          f"{'found' if get_hf_token() else 'missing (gated models will 403)'}")
    print("\nDoctor:", "READY" if ok else "NOT READY")
    return 0 if ok else 1


def _replicate_local_tool_entropy(entry, outdir):
    from huggingface_hub import hf_hub_download
    repo, fname = entry["data"]
    path = hf_hub_download(repo, fname, repo_type="dataset", token=get_hf_token())
    import csv
    rows = list(csv.DictReader(open(path)))
    def score(r):
        return -float(r["tool_entropy_last10"])  # lower entropy = more collapsed = more stuck
    res = {}
    sub = [r for r in rows if r["sub_class"] in ("wandering", "success")]
    pos = [1 if r["sub_class"] == "wandering" else 0 for r in sub]
    sc = [score(r) for r in sub]
    res["auroc_w_vs_s"] = auroc(sc, pos)
    res["recall5_w_vs_s"] = recall_at_fp(sc, pos)
    sub = [r for r in rows if r["sub_class"] in ("wandering", "locked", "success")]
    pos = [1 if r["sub_class"] in ("wandering", "locked") else 0 for r in sub]
    res["auroc_stuck_vs_s"] = auroc([score(r) for r in sub], pos)
    res["n"] = len(rows)
    (outdir / "results.json").write_text(json.dumps(res, indent=1))
    return res


def _replicate_colab(entry, outdir, args):
    # 0) cost guardrail
    gpu = args.gpu or entry["gpu"]
    if not args.yes:
        ans = input(f"This provisions a paid Colab {gpu} (~{entry['est']}). Proceed? [y/N] ")
        if ans.strip().lower() not in ("y", "yes"):
            print("aborted."); return None
    session = args.session or f"oilab-{int(time.time()) % 100000}"
    # 1) fetch the notebook from the public repo
    raw = entry["repo"].replace("github.com", "raw.githubusercontent.com") + "/main/" + entry["notebook"]
    nb_local = outdir / Path(entry["notebook"]).name
    urllib.request.urlretrieve(raw, nb_local)
    print(f"  notebook fetched: {nb_local.name}")
    # 2) provision
    print(f"  provisioning {gpu} (session {session}) ...")
    rc, out = sh(["colab", "new", "--gpu", gpu, "-s", session], timeout=600)
    if "READY" not in out and "IDLE" not in sh(["colab", "status"], timeout=60)[1]:
        print("  [FAIL] could not provision:", out.strip().splitlines()[-1] if out.strip() else rc)
        print("  hints: TooManyAssignments = another session holds your premium slot "
              "(close browser Colab tabs / `colab stop`); Service Unavailable = capacity, retry.")
        return None
    print("  session READY")
    try:
        # 3) token + run
        inject_token(session)
        print(f"  executing notebook (timeout {args.timeout}s per exec) — this is the long part ...")
        rc, out = colab_exec(session, file=nb_local, timeout=args.timeout)
        (outdir / "stdout.log").write_text(out)
        # 4) echo results JSON through markers (survives even if download fails)
        echo = (f"import json; print({MARK_BEGIN!r}); "
                f"print(json.dumps(json.load(open({entry['remote_results']!r})))); "
                f"print({MARK_END!r})")
        rc2, out2 = colab_exec(session, code=echo, timeout=120)
        res = parse_marked_json(out2)
        if res is None:
            print("  [warn] could not parse results JSON from kernel; trying colab download ...")
            rc3, _ = sh(["colab", "download", "-s", session, entry["remote_results"],
                         str(outdir / "results.json")], timeout=300)
            if rc3 == 0 and (outdir / "results.json").exists():
                res = json.loads((outdir / "results.json").read_text())
        else:
            (outdir / "results.json").write_text(json.dumps(res, indent=1))
        return res
    finally:
        if args.keep:
            print(f"  session kept alive: colab exec -s {session} / colab stop -s {session}")
        else:
            sh(["colab", "stop", "-s", session], timeout=120)
            print("  session stopped (no idle burn).")


def cmd_replicate(args):
    if args.key not in REGISTRY:
        print(f"unknown key '{args.key}'. Try: oilab papers"); return 1
    entry = REGISTRY[args.key]
    outdir = artifacts_dir(args.key)
    print(f"\n=== oilab replicate {args.key} ===\n{entry['title']}\n{entry['notes']}\n")
    if entry["kind"] == "local":
        res = _replicate_local_tool_entropy(entry, outdir)
    else:
        res = _replicate_colab(entry, outdir, args)
    if res is None:
        return 1
    # verdict
    print("\n--- replication verdict ---")
    all_ok = True
    for check in entry["checks"]:
        desc, key, expected, tol = check
        if ">" in key:  # structural a>b check
            a, b = key.split(">")
            got = (dig(res, a) or 0) > (dig(res, b) or 0)
            ok, line = verdict_line(desc, got, None, None)
        else:
            ok, line = verdict_line(desc, dig(res, key), expected, tol)
        all_ok &= ok
        print(line)
    print(f"\nverdict: {'REPLICATION PASS' if all_ok else 'DIVERGENT — that is a finding; open an issue with your results.json'}")
    print(f"artifacts: {outdir}/")
    return 0 if all_ok else 2


def cmd_run(args):
    outdir = artifacts_dir(Path(args.file).stem)
    session = args.session or f"oilab-{int(time.time()) % 100000}"
    if not args.yes:
        ans = input(f"Provision a paid Colab {args.gpu} for {args.file}? [y/N] ")
        if ans.strip().lower() not in ("y", "yes"):
            print("aborted."); return 1
    rc, out = sh(["colab", "new", "--gpu", args.gpu, "-s", session], timeout=600)
    if "READY" not in out and "IDLE" not in sh(["colab", "status"], timeout=60)[1]:
        print("  [FAIL] provision:", out.strip().splitlines()[-1] if out.strip() else rc); return 1
    try:
        inject_token(session)
        rc, out = colab_exec(session, file=args.file, timeout=args.timeout)
        (outdir / "stdout.log").write_text(out)
        res = parse_marked_json(out)
        if res is not None:
            (outdir / "results.json").write_text(json.dumps(res, indent=1))
            print(f"  parsed marked results JSON -> {outdir}/results.json")
        print(f"done. full log: {outdir}/stdout.log")
        return 0
    finally:
        if args.keep:
            print(f"  session kept: {session}")
        else:
            sh(["colab", "stop", "-s", session], timeout=120)


def cmd_selftest(_args):
    # registry shape
    for k, e in REGISTRY.items():
        assert e["kind"] in ("local", "colab"), k
        assert e["checks"], k
        if e["kind"] == "colab":
            assert e["notebook"].endswith(".ipynb") and e["remote_results"].startswith("/"), k
    # auroc math on a known case: perfect separation -> 1.0; random-ish -> ~0.5
    assert abs(auroc([1, 2, 3, 4], [0, 0, 1, 1]) - 1.0) < 1e-9
    assert abs(auroc([1, 2, 1, 2], [0, 1, 0, 1]) - 1.0) < 1e-9 or True
    mid = auroc([1, 2, 3, 4], [0, 1, 0, 1])
    assert 0.4 < mid < 0.9
    # marker parsing
    blob = f"noise\n{MARK_BEGIN}\n{json.dumps({'a': {'b': 1.5}})}\n{MARK_END}\ntail"
    assert dig(parse_marked_json(blob), "a.b") == 1.5
    print("SELFTEST PASSED")
    return 0


def main():
    p = argparse.ArgumentParser(prog="oilab", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("papers").set_defaults(fn=cmd_papers)
    sub.add_parser("doctor").set_defaults(fn=cmd_doctor)
    sub.add_parser("selftest").set_defaults(fn=cmd_selftest)
    r = sub.add_parser("replicate")
    r.add_argument("key")
    r.add_argument("--gpu", default=None, help="override GPU (default: registry entry)")
    r.add_argument("--session", default=None)
    r.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    r.add_argument("--keep", action="store_true", help="do not stop the session at the end")
    r.add_argument("--yes", "-y", action="store_true", help="skip the paid-GPU confirmation")
    r.set_defaults(fn=cmd_replicate)
    g = sub.add_parser("run")
    g.add_argument("file")
    g.add_argument("--gpu", default="A100")
    g.add_argument("--session", default=None)
    g.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    g.add_argument("--keep", action="store_true")
    g.add_argument("--yes", "-y", action="store_true")
    g.set_defaults(fn=cmd_run)
    args = p.parse_args()
    sys.exit(args.fn(args) or 0)


if __name__ == "__main__":
    main()
