"""Local operator entry point. The registry has no initialization or export tool."""

import argparse
import json
import subprocess
from uuid import uuid4

import workspace
from registry import encode, registry


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def main(argv=None):
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init")
    commands.add_parser("describe")
    call = commands.add_parser("call")
    call.add_argument("tool")
    call.add_argument("arguments")
    call.add_argument("--summary", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "init":
        try:
            workspace.initialize()
        except FileExistsError:
            print('{"status":"error","error":"already_exists"}')
            return 1
        except (OSError, subprocess.CalledProcessError):
            print('{"status":"error","error":"initialization_failed"}')
            return 1
        print('{"status":"ok"}')
        return 0
    tools = registry()
    if args.command == "describe":
        print(json.dumps(tools.descriptions(), indent=2))
        return 0
    try:
        arguments = json.loads(args.arguments, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        arguments = None
    result = tools.dispatch(args.tool, arguments)
    if args.summary:
        name = f"ch06-1-{uuid4().hex}.json"
        trace = {key: result[key] for key in ("tool", "status", "metadata", "error", "duration_seconds")}
        try:
            with workspace.directory(workspace.ROOT / "scratch") as scratch:
                workspace.create_file(scratch, name, encode(trace) + b"\n")
            result["summary"] = f"scratch/{name}"
        except OSError:
            result["summary_error"] = "export_failed"
    print(encode(result).decode())
    return int(result["status"] != "ok" or "summary_error" in result)


if __name__ == "__main__":
    raise SystemExit(main())
