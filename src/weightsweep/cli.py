"""Command-line interface for weightsweep."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from weightsweep import __version__
from weightsweep.config import (
    add_keep_pattern,
    keep_file_path,
    load_keep_patterns,
    remove_keep_pattern,
)
from weightsweep.demo import create_demo_sandbox
from weightsweep.engine import (
    list_quarantine_runs,
    restore_quarantine_run,
    run_clean,
    run_scan,
)
from weightsweep.html_report import write_html_report
from weightsweep.models import CleanReport, ScanReport
from weightsweep.units import format_age, format_size, parse_duration_seconds, parse_size


class _Palette:
    def __init__(self, enabled: bool) -> None:
        self.bold = "\033[1m" if enabled else ""
        self.dim = "\033[2m" if enabled else ""
        self.green = "\033[32m" if enabled else ""
        self.yellow = "\033[33m" if enabled else ""
        self.red = "\033[31m" if enabled else ""
        self.cyan = "\033[36m" if enabled else ""
        self.magenta = "\033[35m" if enabled else ""
        self.reset = "\033[0m" if enabled else ""


def _use_color(no_color_flag: bool) -> bool:
    if no_color_flag or os.environ.get("NO_COLOR") is not None:
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _render_scan_markdown(report: ScanReport, *, top_n: int = 10) -> str:
    lines = [
        f"## weightsweep v{__version__} Storage Audit Report",
        "",
        f"- **Physical Footprint**: `{format_size(report.total_physical_bytes)}` "
        f"(Logical: `{format_size(report.total_logical_bytes)}`, "
        f"Hardlink-Shared: `{format_size(report.total_shared_hardlink_bytes)}`)",
        f"- **Safe Reclaimable**: `{format_size(report.total_safe_reclaimable_bytes)}` "
        f"| **Max Reclaimable**: `{format_size(report.total_reclaimable_bytes)}`",
        "",
        "| Ecosystem | Items | Physical | Hardlink-Shared | Safe-Clean | Max-Clean |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for eco in report.ecosystems:
        if not eco.exists and eco.physical_bytes == 0:
            continue
        lines.append(
            f"| {eco.display_name} | {eco.item_count} | {format_size(eco.physical_bytes)} | "
            f"{format_size(eco.shared_hardlink_bytes)} | {format_size(eco.safe_reclaimable_bytes)} | "
            f"{format_size(eco.total_reclaimable_bytes)} |"
        )
    if top_n > 0 and report.items:
        lines.extend(["", f"### Top {min(top_n, len(report.items))} Largest Items", ""])
        for it in report.items[:top_n]:
            lines.append(
                f"- `{it.ecosystem}` **{it.label}** — `{format_size(it.physical_bytes)}` "
                f"(reclaimable: `{format_size(it.reclaimable_bytes)}`, safety: `{it.safety}`)"
            )
    return "\n".join(lines)


def _print_scan_summary(report: ScanReport, pal: _Palette, *, show_findings: bool, top_n: int = 15) -> None:
    print(f"{pal.bold}weightsweep v{__version__}{pal.reset} — Cross-Ecosystem AI/ML & Dev Storage Summary "
          f"{pal.dim}({report.duration_ms:.1f} ms){pal.reset}")
    print()

    header = (
        f"{'ECOSYSTEM':<36} {'ITEMS':>6} {'LOGICAL':>11} {'PHYSICAL':>11} "
        f"{'HL-SHARED':>11} {'SAFE-CLEAN':>11} {'MAX-CLEAN':>11}"
    )
    print(f"{pal.bold}{header}{pal.reset}")
    print("-" * len(header))
    for eco in report.ecosystems:
        if not eco.exists and eco.physical_bytes == 0:
            continue
        safe_col = pal.green if eco.safe_reclaimable_bytes > 0 else ""
        safe_end = pal.reset if safe_col else ""
        print(
            f"{eco.display_name:<36} {eco.item_count:>6} "
            f"{format_size(eco.logical_bytes):>11} "
            f"{format_size(eco.physical_bytes):>11} "
            f"{format_size(eco.shared_hardlink_bytes):>11} "
            f"{safe_col}{format_size(eco.safe_reclaimable_bytes):>11}{safe_end} "
            f"{format_size(eco.total_reclaimable_bytes):>11}"
        )
    print("-" * len(header))
    print(
        f"{pal.bold}{'TOTAL (POSIX Inode Deduplicated)':<36}{pal.reset} "
        f"{len(report.items):>6} "
        f"{format_size(report.total_logical_bytes):>11} "
        f"{pal.bold}{format_size(report.total_physical_bytes):>11}{pal.reset} "
        f"{pal.magenta}{format_size(report.total_shared_hardlink_bytes):>11}{pal.reset} "
        f"{pal.green}{format_size(report.total_safe_reclaimable_bytes):>11}{pal.reset} "
        f"{pal.cyan}{format_size(report.total_reclaimable_bytes):>11}{pal.reset}"
    )

    if top_n > 0 and report.items:
        print()
        print(f"{pal.bold}Top {min(top_n, len(report.items))} Largest Cached Items:{pal.reset}")
        for it in report.items[:top_n]:
            badge = (
                f"{pal.red}[LOCKED]{pal.reset}"
                if it.active_lock_pids
                else (
                    f"{pal.green}[SAFE]{pal.reset}"
                    if it.safety == "safe"
                    else (
                        f"{pal.magenta}[SHARED]{pal.reset}"
                        if it.safety == "caution"
                        else f"{pal.cyan}[CACHE]{pal.reset}"
                    )
                )
            )
            age_str = format_age(it.mtime)
            print(
                f"  {it.ecosystem:<8} {format_size(it.physical_bytes):>10} "
                f"(reclaim: {format_size(it.reclaimable_bytes):>10})  "
                f"age:{age_str:<4} {badge} {it.label}"
            )

    if show_findings:
        print()
        print(f"{pal.bold}Health & Orphan Audit Findings ({len(report.findings)}):{pal.reset}")
        if not report.findings:
            print(f"  {pal.green}OK{pal.reset} — Zero orphaned blobs, partial shards, broken links, or budget alerts.")
        else:
            for f in report.findings:
                sev_col = pal.red if f.severity == "error" else (pal.yellow if f.severity == "warning" else pal.cyan)
                rec_tag = f" [reclaimable: {format_size(f.reclaimable_bytes)}]" if f.reclaimable_bytes > 0 else ""
                print(f"  {sev_col}[{f.severity.upper():<7}]{pal.reset} {f.code}: {f.title}{rec_tag}")
                if f.recommendation:
                    print(f"            {pal.dim}-> {f.recommendation}{pal.reset}")

    if report.total_safe_reclaimable_bytes > 0:
        print()
        print(
            f"{pal.dim}Tip: Preview zero-risk cleanup with `weightsweep clean --safe-only`, "
            f"then pass `--apply` to free {format_size(report.total_safe_reclaimable_bytes)}.{pal.reset}"
        )


def _print_clean_report(report: CleanReport, pal: _Palette) -> None:
    mode_badge = f"{pal.yellow}[DRY-RUN PREVIEW]{pal.reset}" if report.dry_run else f"{pal.green}[APPLIED]{pal.reset}"
    print(f"{pal.bold}weightsweep clean{pal.reset} {mode_badge} (policy: {report.mode})")
    print()

    if not report.planned_actions:
        print("  Nothing matched the cleanup policy.")
    else:
        for act in report.planned_actions:
            st_col = pal.red if act.status == "error" else (pal.yellow if report.dry_run else pal.green)
            print(
                f"  {st_col}{act.status.upper():<12}{pal.reset} "
                f"{act.ecosystem:<8} {format_size(act.reclaimable_bytes):>10}  {act.label} ({act.kind})"
            )

    if report.skipped_actions:
        kept_or_locked = [s for s in report.skipped_actions if s.status in ("skipped_kept", "skipped_locked")]
        if kept_or_locked:
            print()
            print(f"{pal.bold}Protected / Skipped Items ({len(kept_or_locked)}):{pal.reset}")
            for sk in kept_or_locked[:20]:
                print(f"  {pal.magenta}{sk.status.upper():<14}{pal.reset} {sk.ecosystem:<8} {sk.label} — {sk.reason}")

    print()
    if report.dry_run:
        print(
            f"Projected physical disk space to free: {pal.bold}{pal.green}"
            f"{format_size(report.total_reclaimable_bytes)}{pal.reset} "
            f"(projected remaining: {format_size(report.remaining_physical_bytes)})"
        )
        print(
            f"{pal.dim}No files were modified. Re-run with `--apply` "
            f"(and optional `--quarantine`) to execute.{pal.reset}"
        )
    else:
        print(
            f"Physical disk space freed: {pal.bold}{pal.green}{format_size(report.freed_physical_bytes)}{pal.reset} "
            f"(remaining cache footprint: {format_size(report.remaining_physical_bytes)})"
        )
        if report.quarantine_run_id:
            print(
                f"Quarantine snapshot saved: {pal.cyan}{report.quarantine_run_id}{pal.reset} "
                f"(undo anytime via `weightsweep restore {report.quarantine_run_id}`)"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="weightsweep",
        description=(
            "Zero-dependency cross-ecosystem local AI/ML model & developer cache auditor, "
            "hardlink-aware physical space calculator, and safe reclaimer CLI."
        ),
    )
    parser.add_argument("--version", action="version", version=f"weightsweep {__version__}")
    sub = parser.add_subparsers(dest="command")

    def add_common_scan_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--root",
            action="append",
            default=None,
            metavar="DIR",
            help="Scan custom root/mount directory instead of default $HOME (repeatable)",
        )
        p.add_argument(
            "--target",
            default="all",
            help=(
                "Comma-separated ecosystems: "
                "hf,ollama,lmstudio,llamacpp,comfyui,torch,conda,uv,pip,dev (default: all)"
            ),
        )
        p.add_argument("--html", metavar="FILE", help="Write self-contained offline HTML audit dashboard")
        p.add_argument(
            "--markdown",
            "--md",
            dest="markdown",
            action="store_true",
            help="Emit GitHub-Flavored Markdown table to stdout",
        )
        p.add_argument("--json", action="store_true", help="Emit machine-readable JSON to stdout")
        p.add_argument("--no-color", action="store_true", help="Disable ANSI terminal colors")

    # 1. scan
    p_scan = sub.add_parser("scan", help="Summarize physical & reclaimable AI/ML and dev cache usage.")
    add_common_scan_args(p_scan)
    p_scan.add_argument("--top", type=int, default=15, metavar="N", help="Show top N largest items (default: 15)")

    # 2. audit
    p_audit = sub.add_parser(
        "audit",
        help="Deep-inspect orphan blobs, partial shards, broken symlinks, cross-tool duplicates & budget.",
    )
    add_common_scan_args(p_audit)
    p_audit.add_argument("--top", type=int, default=10, metavar="N", help="Show top N largest items (default: 10)")
    p_audit.add_argument(
        "--warn-over",
        metavar="SIZE",
        help="Exit with code 2 if total physical cache size exceeds SIZE (e.g. 100G, 500M)",
    )
    p_audit.add_argument(
        "--fail-on-findings",
        action="store_true",
        help="Exit with code 2 if any error or warning audit finding is present",
    )

    # 3. clean
    p_clean = sub.add_parser(
        "clean",
        help="Preview (dry-run default) or safely reclaim orphaned/stale caches with lock & whitelist protection.",
    )
    p_clean.add_argument("--root", action="append", default=None, metavar="DIR", help="Custom cache root(s)")
    p_clean.add_argument("--target", default="all", help="Comma-separated ecosystems to clean (default: all)")
    p_clean.add_argument(
        "--safe-only",
        action="store_true",
        help="Clean only zero-risk orphans, incomplete downloads, broken links, and leftover tarballs (default)",
    )
    p_clean.add_argument(
        "--older-than",
        metavar="AGE",
        help="Select cached items unused/unmodified for longer than AGE (e.g. 30d, 12h, 2w)",
    )
    p_clean.add_argument(
        "--max-size",
        metavar="SIZE",
        help="LRU-evict oldest items until physical cache footprint fits within SIZE (e.g. 50G)",
    )
    p_clean.add_argument(
        "--all-cache",
        action="store_true",
        help="Select all unlocked, non-whitelisted reclaimable cache items in target ecosystem(s)",
    )
    p_clean.add_argument(
        "--keep",
        action="append",
        default=[],
        metavar="PATTERN",
        help="Protect matching model/path glob during this run (repeatable; complements keep.toml)",
    )
    p_clean.add_argument(
        "--quarantine",
        nargs="?",
        const="__DEFAULT__",
        default=None,
        metavar="DIR",
        help="Move items to reversible quarantine with SHA-256 manifest instead of permanent deletion",
    )
    p_clean.add_argument("--dry-run", action="store_true", help="Preview actions without modifying disk (default)")
    p_clean.add_argument("--apply", action="store_true", help="Actually delete or quarantine the planned items")
    p_clean.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_clean.add_argument("--no-color", action="store_true", help="Disable ANSI terminal colors")

    # 4. keep
    p_keep = sub.add_parser("keep", help="Manage persistent protection whitelist (keep.toml).")
    p_keep.add_argument("action", choices=["list", "add", "remove"], help="Whitelist action")
    p_keep.add_argument("pattern", nargs="?", help="Model name, ecosystem:label, or glob pattern")
    p_keep.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    # 5. restore
    p_rest = sub.add_parser("restore", help="List or restore quarantined cleanup snapshots with SHA-256 verification.")
    p_rest.add_argument("run_id", nargs="?", default="latest", help="Quarantine run ID or 'latest' (default: latest)")
    p_rest.add_argument("--list", action="store_true", help="List available quarantine snapshots")
    p_rest.add_argument("--quarantine", metavar="DIR", help="Custom quarantine base directory")
    p_rest.add_argument("--overwrite", action="store_true", help="Overwrite if destination file was recreated")
    p_rest.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    # 6. demo
    p_demo = sub.add_parser(
        "demo",
        help="Generate an isolated multi-ecosystem sandbox and run a full audit + HTML demo.",
    )
    p_demo.add_argument("--dir", metavar="DIR", required=True, help="Target directory for isolated demo sandbox")
    p_demo.add_argument("--html", metavar="FILE", help="Optional path for offline HTML audit report")
    p_demo.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    p_demo.add_argument("--no-color", action="store_true", help="Disable ANSI terminal colors")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0

    try:
        if args.command in ("scan", "audit"):
            pal = _Palette(_use_color(args.no_color))
            roots = [Path(r) for r in args.root] if args.root else None
            warn_bytes = parse_size(args.warn_over) if getattr(args, "warn_over", None) else None
            report, _inodes = run_scan(targets=args.target, custom_roots=roots, warn_over_bytes=warn_bytes)

            if args.html:
                write_html_report(report, Path(args.html))

            if args.json:
                print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            elif getattr(args, "markdown", False):
                print(_render_scan_markdown(report, top_n=args.top))
            else:
                _print_scan_summary(
                    report,
                    pal,
                    show_findings=(args.command == "audit" or bool(report.over_budget)),
                    top_n=args.top,
                )
                if args.html:
                    print(f"\nOffline HTML report written to: {args.html}")

            if report.over_budget:
                return 2
            if getattr(args, "fail_on_findings", False):
                if any(f.severity in ("error", "warning") for f in report.findings):
                    return 2
            return 0

        if args.command == "clean":
            if args.dry_run and args.apply:
                print("Error: --dry-run and --apply cannot be used together.", file=sys.stderr)
                return 1
            pal = _Palette(_use_color(args.no_color))
            roots = [Path(r) for r in args.root] if args.root else None
            older_sec = parse_duration_seconds(args.older_than) if args.older_than else None
            max_sz = parse_size(args.max_size) if args.max_size else None

            q_dir: Path | None = None
            use_def_q = False
            if args.quarantine == "__DEFAULT__":
                use_def_q = True
            elif args.quarantine:
                q_dir = Path(args.quarantine)

            creport = run_clean(
                targets=args.target,
                custom_roots=roots,
                safe_only=args.safe_only,
                older_than_seconds=older_sec,
                max_size_bytes=max_sz,
                all_cache=args.all_cache,
                extra_keep_patterns=args.keep,
                quarantine_dir=q_dir,
                use_default_quarantine=use_def_q,
                apply=args.apply,
            )
            if args.json:
                print(json.dumps(creport.to_dict(), indent=2, ensure_ascii=False))
            else:
                _print_clean_report(creport, pal)
            return 1 if any(a.status == "error" for a in creport.planned_actions) else 0

        if args.command == "keep":
            kpath = keep_file_path()
            if args.action == "list":
                pats = load_keep_patterns()
                if args.json:
                    print(json.dumps({"path": str(kpath), "patterns": pats}, indent=2, ensure_ascii=False))
                else:
                    print(f"Whitelist file: {kpath} ({len(pats)} pattern(s))")
                    for p in pats:
                        print(f"  - {p}")
                return 0

            if not args.pattern:
                print(f"Error: `weightsweep keep {args.action}` requires a PATTERN.", file=sys.stderr)
                return 1
            if args.action == "add":
                changed, pats = add_keep_pattern(args.pattern)
                if args.json:
                    print(json.dumps({"added": changed, "patterns": pats}, indent=2, ensure_ascii=False))
                else:
                    verb = "Added" if changed else "Already present"
                    print(f"{verb}: {args.pattern!r} ({len(pats)} total pattern(s) in {kpath})")
                return 0
            if args.action == "remove":
                changed, pats = remove_keep_pattern(args.pattern)
                if args.json:
                    print(json.dumps({"removed": changed, "patterns": pats}, indent=2, ensure_ascii=False))
                else:
                    verb = "Removed" if changed else "Pattern not found"
                    print(f"{verb}: {args.pattern!r} ({len(pats)} remaining pattern(s) in {kpath})")
                return 0 if changed else 1

        if args.command == "restore":
            q_base = Path(args.quarantine) if args.quarantine else None
            if args.list:
                runs = list_quarantine_runs(quarantine_dir=q_base)
                if args.json:
                    print(json.dumps(runs, indent=2, ensure_ascii=False))
                else:
                    if not runs:
                        print("No quarantine snapshots found.")
                    else:
                        print(f"Available Quarantine Snapshots ({len(runs)}):")
                        for r in runs:
                            print(
                                f"  {r['run_id']}  |  {r['created_at']}  |  "
                                f"{r['entry_count']} entry(ies)  |  "
                                f"{format_size(r['total_reclaimable_bytes'])}  |  {r['mode']}"
                            )
                return 0

            res = restore_quarantine_run(args.run_id, quarantine_dir=q_base, overwrite=args.overwrite)
            if args.json:
                print(json.dumps(res, indent=2, ensure_ascii=False))
            else:
                print(
                    f"Restored quarantine snapshot {res['run_id']}: "
                    f"{res['restored_count']} entry(ies) ({format_size(res['restored_bytes'])}) verified via SHA-256."
                )
            return 0

        if args.command == "demo":
            pal = _Palette(_use_color(args.no_color))
            sandbox = create_demo_sandbox(Path(args.dir))
            report, _inodes = run_scan(custom_roots=[sandbox], detect_locks=False)
            if args.html:
                write_html_report(report, Path(args.html))
            if args.json:
                print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
            else:
                _print_scan_summary(report, pal, show_findings=True, top_n=12)
                if args.html:
                    print(f"\nDemo HTML report written to: {args.html}")
            return 0

    except (ValueError, FileNotFoundError, FileExistsError, PermissionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0
