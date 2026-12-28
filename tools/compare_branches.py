#!/usr/bin/env python3
"""
Checks that two versions of PyHierarchicalTsetlinMachineCUDA behave identically on
examples/CompositionalGeneralizationBenchmark.py.

Each version is exported to its own directory, and the *same* benchmark script (by default
the one from version B) is run against each library with identical arguments and seeds.
The outputs (stdout including the printed hierarchy with TA states, plus the statistics and
hierarchy files) are compared line by line, ignoring timing lines.

For a pure refactoring the runs should be bit-identical, since the feedback modes that exist
in both versions consume the random number streams in the same order. If they are not, run
with --determinism-check first: it runs version A twice, to see whether a configuration is
deterministic at all on your GPU.

Usage (from the repository root, on a machine with CUDA):

	python3 tools/compare_branches.py                      # main vs. current working tree
	python3 tools/compare_branches.py --a main --b shared_feedback_integrated
	python3 tools/compare_branches.py --only hierarchical_uniform rotations --epochs 5
	python3 tools/compare_branches.py --determinism-check
"""

import argparse
import difflib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import io
import tempfile

REPOSITORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = "PyHierarchicalTsetlinMachineCUDA"
BENCHMARK = os.path.join("examples", "CompositionalGeneralizationBenchmark.py")
WORKTREE = "WORKTREE"

# Small, fast settings shared by all configurations. Override with --base.
BASE_ARGUMENTS = [
	"--epochs", "3",
	"--runs", "1",
	"--number-of-examples", "4000",
	"--number-of-clauses", "8",
	"--T", "100",
	"--s", "10.0",
	"--weighted-clauses",
	"--extended-statistics",
	"--print-hierarchy",
	"--write-hierarchy-to-file",
]

# Each configuration exercises a different propagation kernel.
CONFIGURATIONS = {
	# OR_ALTERNATIVES without sampling -> propagate_feedback
	"flat_none": ["--number-of-or-alternatives", "4"],
	"hierarchical_none": ["--hierarchical", "--number-of-or-alternatives", "3", "--number-of-or-alternatives-interior", "4"],
	# OR_ALTERNATIVES with sampling
	"hierarchical_uniform": ["--hierarchical", "--number-of-or-alternatives", "3", "--number-of-or-alternatives-interior", "4", "--feedback-sampling", "uniform"],
	"hierarchical_proportional": ["--hierarchical", "--number-of-or-alternatives", "3", "--number-of-or-alternatives-interior", "4", "--feedback-sampling", "proportional"],
	# OR_GROUP_CONVOLUTION at the root
	"rotations_none": ["--hierarchical-rotations", "--number-of-or-alternatives-interior", "4"],
	"rotations_uniform_local_p": ["--hierarchical-rotations", "--number-of-or-alternatives-interior", "4", "--feedback-sampling", "uniform", "--local-update-p"],
	"rotations_proportional_ratios": ["--hierarchical-rotations", "--number-of-or-alternatives-interior", "4", "--feedback-sampling", "proportional", "--type-ia-ii-ratio-weights", "0.25", "--type-ia-ii-ratio-clauses", "1.25"],
	# AND groups only
	"vanilla": ["--vanilla"],
}

# Lines that legitimately differ between runs.
IGNORED = re.compile(r"(Testing time|Training time|^LIBRARY )")


def export(version, destination):
	"""Writes the package and the benchmark of a version (git ref or WORKTREE) to destination."""
	os.makedirs(destination)
	if version == WORKTREE:
		shutil.copytree(os.path.join(REPOSITORY, PACKAGE), os.path.join(destination, PACKAGE),
			ignore=shutil.ignore_patterns("__pycache__"))
		os.makedirs(os.path.join(destination, "examples"))
		shutil.copy(os.path.join(REPOSITORY, BENCHMARK), os.path.join(destination, BENCHMARK))
		return

	archive = subprocess.run(
		["git", "-C", REPOSITORY, "archive", "--format=tar", version, PACKAGE, BENCHMARK],
		check=True, capture_output=True
	).stdout
	with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
		tar.extractall(destination)


def describe(version):
	if version == WORKTREE:
		return "working tree (including uncommitted changes)"
	commit = subprocess.run(["git", "-C", REPOSITORY, "rev-parse", "--short", version],
		check=True, capture_output=True, text=True).stdout.strip()
	return "%s (%s)" % (version, commit)


# Runs the benchmark with the library of one version first on the path, and reports where it
# was imported from so that an installed copy cannot silently take its place.
LAUNCHER = """
import runpy, sys
library, benchmark = sys.argv[1], sys.argv[2]
sys.path.insert(0, library)
import PyHierarchicalTsetlinMachineCUDA as package
print("LIBRARY", package.__file__, flush=True)
if not package.__file__.startswith(library):
	sys.exit("Imported %s instead of the library in %s" % (package.__file__, library))
sys.argv = [benchmark] + sys.argv[3:]
runpy.run_path(benchmark, run_name="__main__")
"""


def run(library, benchmark, arguments, directory):
	os.makedirs(directory)
	log = os.path.join(directory, "stdout.txt")
	# Warnings (nvcc, NumPy) go to stderr. They contain the version's path and depend on PyCUDA's
	# compile cache, so they are kept apart and not compared.
	errors = os.path.join(directory, "stderr.txt")
	with open(log, "w") as f, open(errors, "w") as g:
		result = subprocess.run(
			[sys.executable, "-c", LAUNCHER, library, benchmark] + arguments,
			cwd=directory, stdout=f, stderr=g
		)
	if result.returncode != 0:
		with open(errors) as f:
			tail = f.readlines()[-20:]
		raise RuntimeError("Benchmark failed in %s:\n%s" % (directory, "".join(tail)))

	outputs = {"stdout": log}
	for name in sorted(os.listdir(directory)):
		if name.startswith("compositional_generalization_statistics_"):
			outputs["statistics"] = os.path.join(directory, name)
		elif name.startswith("compositional_generalization_hierarchy_"):
			outputs["hierarchy"] = os.path.join(directory, name)
	return outputs


def read(path):
	with open(path) as f:
		return [line for line in f.read().splitlines() if not IGNORED.search(line)]


def compare(outputs_a, outputs_b, label_a, label_b):
	"""Returns a list of human readable differences, empty if identical."""
	differences = []
	for kind in sorted(set(outputs_a) | set(outputs_b)):
		if kind not in outputs_a or kind not in outputs_b:
			differences.append("%s: produced by only one version" % kind)
			continue

		lines_a, lines_b = read(outputs_a[kind]), read(outputs_b[kind])
		if lines_a == lines_b:
			continue

		first = next((i for i, (x, y) in enumerate(zip(lines_a, lines_b)) if x != y), min(len(lines_a), len(lines_b)))
		epoch = next((line for line in reversed(lines_a[:first + 1]) if "EPOCH #" in line), "before the first epoch report")
		diff = difflib.unified_diff(lines_a[max(0, first - 3):first + 6], lines_b[max(0, first - 3):first + 6],
			fromfile=label_a, tofile=label_b, lineterm="", n=3)
		differences.append("%s: first difference at line %d (%s)\n%s" % (kind, first + 1, epoch.strip(), "\n".join(diff)))
	return differences


def main():
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument("--a", default="main", help="Reference version: a git ref or %s (default: main)" % WORKTREE)
	parser.add_argument("--b", default=WORKTREE, help="Version under test: a git ref or %s (default: %s)" % (WORKTREE, WORKTREE))
	parser.add_argument("--benchmark-from", default="b", choices=["a", "b", "own"],
		help="Whose benchmark script to run. 'own' runs each version's own script (default: b)")
	parser.add_argument("--only", nargs="+", choices=sorted(CONFIGURATIONS), help="Run only these configurations")
	parser.add_argument("--epochs", type=int, help="Overrides the number of epochs in the base arguments")
	parser.add_argument("--base", nargs=argparse.REMAINDER, help="Replaces the base arguments (put last)")
	parser.add_argument("--determinism-check", action="store_true", help="Runs version A twice instead of A against B")
	parser.add_argument("--smoke-test-shared", action="store_true",
		help="Also runs --feedback-sampling shared on version B (not compared, only checked to run)")
	parser.add_argument("--keep", action="store_true", help="Keeps the run directories")
	parser.add_argument("--work-directory", help="Where to put exported versions and runs (default: a temporary directory)")
	args = parser.parse_args()

	base = list(args.base) if args.base else list(BASE_ARGUMENTS)
	if args.epochs is not None:
		if "--epochs" in base:
			base[base.index("--epochs") + 1] = str(args.epochs)
		else:
			base += ["--epochs", str(args.epochs)]

	version_b = args.a if args.determinism_check else args.b
	work = args.work_directory or tempfile.mkdtemp(prefix="compare_branches_")
	os.makedirs(work, exist_ok=True)

	print("A: %s" % describe(args.a))
	print("B: %s%s" % (describe(version_b), " (determinism check: A run twice)" if args.determinism_check else ""))
	print("Work directory: %s\n" % work)

	library_a, library_b = os.path.join(work, "library_a"), os.path.join(work, "library_b")
	export(args.a, library_a)
	export(version_b, library_b)

	def benchmark_for(library):
		if args.benchmark_from == "own":
			return os.path.join(library, BENCHMARK)
		return os.path.join(library_a if args.benchmark_from == "a" else library_b, BENCHMARK)

	failed = []
	for name in (args.only or list(CONFIGURATIONS)):
		arguments = base + CONFIGURATIONS[name]
		print("%-32s" % name, end="", flush=True)
		try:
			outputs_a = run(library_a, benchmark_for(library_a), arguments, os.path.join(work, name, "a"))
			outputs_b = run(library_b, benchmark_for(library_b), arguments, os.path.join(work, name, "b"))
		except RuntimeError as error:
			print("ERROR\n%s\n" % error)
			failed.append(name)
			continue

		differences = compare(outputs_a, outputs_b, "A/" + name, "B/" + name)
		if differences:
			print("DIFFERENT")
			for difference in differences:
				print("  " + difference.replace("\n", "\n  "))
			print()
			failed.append(name)
		else:
			print("identical (%d lines of output)" % len(read(outputs_a["stdout"])))

	if args.smoke_test_shared and not args.determinism_check:
		name = "smoke_shared"
		arguments = base + CONFIGURATIONS["hierarchical_none"] + ["--feedback-sampling", "shared"]
		print("%-32s" % name, end="", flush=True)
		try:
			outputs = run(library_b, benchmark_for(library_b), arguments, os.path.join(work, name, "b"))
			accuracies = [line for line in read(outputs["stdout"]) if line.startswith("Testing accuracy:")]
			print("ran, %s" % (accuracies[-1] if accuracies else "no accuracy reported"))
		except RuntimeError as error:
			print("ERROR\n%s\n" % error)
			failed.append(name)

	print()
	if failed:
		print("FAILED: %s" % ", ".join(failed))
		print("Run directories kept in %s" % work)
	else:
		print("All configurations identical.")
		if not args.keep and not args.work_directory:
			shutil.rmtree(work)

	sys.exit(1 if failed else 0)


if __name__ == "__main__":
	main()
