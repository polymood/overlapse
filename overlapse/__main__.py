import argparse
import sys

from .project_file import EXTENSION, open_project


def main():
    parser = argparse.ArgumentParser(prog="overlapse", description="Stitch overlapping photos into one picture.")
    parser.add_argument("paths", nargs="*", help=f"photos, folders, ZIPs or one {EXTENSION} project")
    parser.add_argument("--export", metavar="FOLDER",
                        help="no window: run everything with automatic settings and write the files here")
    arguments = parser.parse_args()
    if arguments.export:
        return export_without_window(arguments.paths, arguments.export)
    from .ui.window import run_app
    return run_app(arguments.paths)


def export_without_window(paths, folder):
    from .project import Project
    printed = []

    def report(fraction, message=""):
        if message and message not in printed[-1:]:
            printed.append(message)
            print(message, flush=True)

    try:
        project = Project()
        if len(paths) == 1 and paths[0].endswith(EXTENSION):
            open_project(project, paths[0], report)
        else:
            project.load(paths, report)
        if not project.is_aligned:
            project.align(report)
        left_out = len(project.frames) - len(project.placed)
        if left_out:
            print(f"{left_out} of {len(project.frames)} photos did not fit and were left out", file=sys.stderr)
        project.build(report)
        project.export_options.folder = folder
        for path in project.export(report):
            print(path)
    except (ValueError, OSError, RuntimeError) as error:
        print(f"overlapse: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
